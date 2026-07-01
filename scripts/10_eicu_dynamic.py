"""
Phase 4 Priority 1: eICU Dynamic Landmark Analysis
====================================================
Replicates MIMIC multi-landmark design on eICU:
  - Every 6h landmark from ICU+24h
  - 24h observation, 24h prediction window
  - Stop after KDIGO 2-3 event
  - 29 features matching MIMIC exactly
  - Frozen MIMIC models → evaluate on eICU dynamic test set
  - Patient-weighted Brier + 1000 bootstrap
"""
import sys, os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.dirname(_SCRIPT_DIR) if os.path.basename(_SCRIPT_DIR) in ("scripts", "support") else _SCRIPT_DIR
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)
from paths import DATA_DIR, EICU_DB, MODEL_DIR, PHASE4_P1_RESULTS_NPZ
import duckdb, pandas as pd, numpy as np, time, os, sys
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
import joblib, warnings
warnings.filterwarnings('ignore')
np.random.seed(42)

DB_PATH = EICU_DB
MODEL_DIR = DATA_DIR
OUT_DIR = DATA_DIR
LOG_PATH = f"{OUT_DIR}/phase4_p1_log.txt"
os.makedirs(OUT_DIR, exist_ok=True)

def log(msg):
    print(msg, flush=True)
    with open(LOG_PATH, 'a', encoding='utf-8') as f:
        f.write(msg + '\n')

T0 = time.time()

# ============================================================
# STEP P1.1: Load eICU data, filter, extract Cr time series
# ============================================================
log("=" * 70)
log("P1.1: Load eICU cohort + creatinine time series")
log("=" * 70)

con = duckdb.connect(DB_PATH)
t1 = time.time()

# Base cohort: use the precomputed views from phase3
# eicu_eligible: age>=18, LOS>=1440min
# eicu_bl: baseline Cr
eligible = con.execute("""
    SELECT e.patientunitstayid, e.uniquepid, e.gender, e.age, e.hospitalid,
           e.unittype, e.icu_los_minutes, e.icu_los_hours,
           b.baseline_cr
    FROM eicu_eligible e
    JOIN eicu_bl b ON e.patientunitstayid = b.patientunitstayid
""").df()
log(f"  Eligible with baseline Cr: {len(eligible):,} stays")

# Get all Cr measurements for these stays, filter outliers
# eICU time is in MINUTES from admission (offset=0)
cr_all = con.execute(f"""
    SELECT cr.patientunitstayid, cr.cr_offset_minutes, cr.valuenum
    FROM cr_eicu cr
    WHERE cr.patientunitstayid IN ({','.join(str(int(x)) for x in eligible['patientunitstayid'].values[:100])})
""").df()

# Too many IDs for IN clause — use a temp table
con.register('_eligible_ids', eligible[['patientunitstayid']])
con.execute("DROP TABLE IF EXISTS eligible_ids")
con.execute("CREATE TEMP TABLE eligible_ids AS SELECT * FROM _eligible_ids")
con.unregister('_eligible_ids')

cr_all = con.execute("""
    SELECT cr.patientunitstayid, cr.cr_offset_minutes, cr.valuenum
    FROM cr_eicu cr
    JOIN eligible_ids e ON cr.patientunitstayid = e.patientunitstayid
    WHERE cr.cr_offset_minutes >= 0
      AND cr.valuenum > 0 AND cr.valuenum < 100
    ORDER BY cr.patientunitstayid, cr.cr_offset_minutes
""").df()
log(f"  Cr measurements (offset>=0): {len(cr_all):,} from {cr_all['patientunitstayid'].nunique():,} stays")
log(f"  Loaded in {time.time()-t1:.0f}s")

# Filter to stays with at least 1 Cr in [0, 1440] (need obs window data)
obs_cr = cr_all[cr_all['cr_offset_minutes'] <= 1440]
stays_with_obs = obs_cr['patientunitstayid'].unique()
eligible = eligible[eligible['patientunitstayid'].isin(stays_with_obs)].copy()
log(f"  Stays with Cr in first 24h: {len(eligible):,}")

con.close()

# ============================================================
# STEP P1.2: Sliding landmark windows
# ============================================================
log("\n" + "=" * 70)
log("P1.2: Sliding landmark windows (every 6h)")
log("=" * 70)

t2 = time.time()

# For each stay, precompute the Cr time series as arrays
cr_groups = {pid: group for pid, group in cr_all.groupby('patientunitstayid')}

# Landmark parameters
STEP_MINUTES = 360       # 6h
OBS_WINDOW = 1440        # 24h observation
PRED_WINDOW = 1440       # 24h prediction
FIRST_LM = 1440          # ICU+24h
MAX_LM = 7 * 24 * 60     # Max 7 days

# Precompute for each stay: Cr arrays
def get_cr_arrays(cr_df):
    """Return sorted arrays of offset_minutes and valuenum"""
    cr_df = cr_df.sort_values('cr_offset_minutes')
    return cr_df['cr_offset_minutes'].values, cr_df['valuenum'].values

eligible['cr_offsets'] = eligible['patientunitstayid'].map(
    lambda pid: cr_groups.get(pid, pd.DataFrame())['cr_offset_minutes'].values if pid in cr_groups else np.array([]))
eligible['cr_values'] = eligible['patientunitstayid'].map(
    lambda pid: cr_groups.get(pid, pd.DataFrame())['valuenum'].values if pid in cr_groups else np.array([]))

# Generate windows
windows = []
stay_windows = {}  # track windows per stay for event-stop logic

# Pre-sort eligible for faster processing
log(f"  Generating windows for {len(eligible):,} stays...", flush=True)
progress_every = max(1, len(eligible) // 20)

for i, (_, row) in enumerate(eligible.iterrows()):
    pid = row['patientunitstayid']
    offsets = row['cr_offsets']
    values = row['cr_values']
    baseline_cr = row['baseline_cr']
    los_min = row['icu_los_minutes']
    age_val = row['age']
    gender_val = row['gender']
    hosp_id = row['hospitalid']
    
    if len(offsets) == 0:
        continue
    
    # Slide landmarks
    t = FIRST_LM  # 1440 = ICU+24h in minutes
    event_occurred = False
    n_win_this_stay = 0
    
    while t <= min(los_min, MAX_LM) and not event_occurred:
        # Observation window [t-OBS_WINDOW, t]
        obs_start = t - OBS_WINDOW
        obs_end = t
        
        obs_mask = (offsets >= obs_start) & (offsets <= obs_end)
        obs_values = values[obs_mask]
        obs_offsets = offsets[obs_mask]
        n_obs = len(obs_values)
        
        # Need at least 1 Cr measurement in obs window to define landmark
        # Closest Cr to t
        closest_idx = np.argmin(np.abs(offsets - t))
        cr_current = values[closest_idx]
        cr_ratio = cr_current / max(baseline_cr, 0.1)
        
        # KDIGO stage at landmark
        if cr_ratio >= 3.0 or cr_current >= 4.0:
            kdigo_lm = 3
        elif cr_ratio >= 2.0:
            kdigo_lm = 2
        elif cr_ratio >= 1.5 or (cr_ratio >= 1.0 and cr_current - baseline_cr >= 0.3):
            kdigo_lm = 1
        else:
            kdigo_lm = 0
        
        # KDIGO < 2 filter (risk set)
        if kdigo_lm >= 2:
            t += STEP_MINUTES
            continue
        
        # Prediction window [t, t+PRED_WINDOW]
        pred_mask = (offsets > t) & (offsets <= t + PRED_WINDOW)
        pred_values = values[pred_mask]
        
        # Outcome: KDIGO 2-3 in prediction window
        outcome = 0
        for cr_p in pred_values:
            r_p = cr_p / max(baseline_cr, 0.1)
            if r_p >= 2.0 or cr_p >= 4.0:
                outcome = 1
                event_occurred = True
                break
        
        # Observation window Cr features
        if n_obs > 0:
            cr_min_obs = obs_values.min()
            cr_max_obs = obs_values.max()
            cr_mean_obs = obs_values.mean()
            cr_std_obs = obs_values.std(ddof=1) if n_obs >= 2 else 0.0
            cr_first = obs_values[0]
            cr_last = obs_values[-1]
            # Hours-based features
            hours_before = (t - obs_offsets) / 60.0
            hrs_last = hours_before.min()  # hours since last Cr
            cr_span = (obs_offsets[-1] - obs_offsets[0]) / 60.0  # span in hours
            
            # Interval features
            if n_obs >= 2:
                intervals = np.diff(np.sort(obs_offsets)) / 60.0
                cr_intvl = intervals.mean()
            else:
                cr_intvl = 24.0
            
            # Cluster ratio: Cr in last 6h / Cr in [6h,24h] before landmark
            recent_mask = (obs_offsets >= t - 6*60) & (obs_offsets <= t)
            earlier_mask = (obs_offsets >= t - 24*60) & (obs_offsets < t - 6*60)
            n_recent = recent_mask.sum()
            n_earlier = earlier_mask.sum()
            cr_clust = n_recent / max(n_earlier, 1)
            
            meas_dens = n_obs / max(cr_span, 1)
            cr_cv = cr_std_obs / max(cr_mean_obs, 0.1)
            cr_slope = cr_last - cr_first
        else:
            cr_min_obs = cr_current; cr_max_obs = cr_current
            cr_mean_obs = cr_current; cr_std_obs = 0.0
            cr_first = cr_current; cr_last = cr_current
            hrs_last = 24.0; cr_span = 0.0; cr_intvl = 24.0
            cr_clust = 0.0; meas_dens = 0.0; cr_cv = 0.0; cr_slope = 0.0
        
        windows.append({
            'patientunitstayid': pid,
            'landmark_minutes': t,
            'landmark_hours': t / 60.0,
            'age': age_val,
            'gender': gender_val,
            'hospitalid': hosp_id,
            'baseline_cr': baseline_cr,
            'cr_current': cr_current,
            'cr_ratio': cr_ratio,
            'cr_delta': cr_current - baseline_cr,
            'kdigo_stage': kdigo_lm,
            'outcome_kdigo23': outcome,
            'n_cr_measurements': n_obs,
            'hours_since_last_cr': hrs_last,
            'cr_time_span_hours': cr_span,
            'cr_mean_interval_hours': cr_intvl,
            'cr_min_obs': cr_min_obs,
            'cr_max_obs': cr_max_obs,
            'cr_mean_obs': cr_mean_obs,
            'cr_std_obs': cr_std_obs,
            'cr_first_obs': cr_first,
            'cr_last_obs': cr_last,
            'cr_cluster_ratio': cr_clust,
            'cr_slope': cr_slope,
            'meas_dens': meas_dens,
            'cr_cv': cr_cv,
        })
        n_win_this_stay += 1
        
        t += STEP_MINUTES
    
    if n_win_this_stay > 0:
        stay_windows[pid] = n_win_this_stay
    
    if (i+1) % progress_every == 0:
        pct = (i+1)/len(eligible)*100
        elapsed = time.time() - t2
        log(f"    {i+1:,}/{len(eligible):,} stays ({pct:.0f}%), {len(windows):,} windows, {elapsed:.0f}s")

df_win = pd.DataFrame(windows)
log(f"\n  Generated {len(df_win):,} windows from {df_win['patientunitstayid'].nunique():,} stays")
log(f"  Mean windows/stay: {len(df_win)/df_win['patientunitstayid'].nunique():.1f}")
log(f"  Outcome rate: {df_win['outcome_kdigo23'].mean()*100:.2f}%")
log(f"  Window generation: {time.time()-t2:.0f}s")

# ============================================================
# STEP P1.3: Feature Engineering (29 columns, matching MIMIC)
# ============================================================
log("\n" + "=" * 70)
log("P1.3: Feature Engineering (29 cols)")
log("=" * 70)

t3 = time.time()

X = pd.DataFrame(index=df_win.index, dtype=np.float32)

# Non-M features (12)
X['age'] = df_win['age'].astype(np.float32)
X['gender'] = (df_win['gender'].str.upper() == 'FEMALE').astype(np.float32)
X['cr_baseline'] = df_win['baseline_cr'].astype(np.float32)
X['cr_current'] = df_win['cr_current'].astype(np.float32)
X['cr_ratio'] = df_win['cr_ratio'].astype(np.float32)
X['cr_delta'] = df_win['cr_delta'].astype(np.float32)
X['cr_slope'] = df_win['cr_slope'].astype(np.float32)
X['cr_min'] = df_win['cr_min_obs'].astype(np.float32)
X['cr_max'] = df_win['cr_max_obs'].astype(np.float32)
X['cr_mean'] = df_win['cr_mean_obs'].astype(np.float32)
X['cr_std'] = df_win['cr_std_obs'].astype(np.float32)
X['kdigo'] = df_win['kdigo_stage'].astype(np.float32)

# M features (17) — must match MIMIC EXACTLY
M_COLS = ['n_cr_m','hrs_last','cr_span','cr_intvl','cr_std_m','cr_delta_m',
          'cr_clust','cr_cv','meas_dens','long_gap','one_cr','rising','falling',
          'hour_lm','night','wknd','biz_hr']

X['n_cr_m'] = df_win['n_cr_measurements'].fillna(0).astype(np.float32)
X['hrs_last'] = df_win['hours_since_last_cr'].fillna(24).astype(np.float32)
X['cr_span'] = df_win['cr_time_span_hours'].fillna(0).astype(np.float32)
X['cr_intvl'] = df_win['cr_mean_interval_hours'].fillna(24).astype(np.float32)
X['cr_std_m'] = df_win['cr_std_obs'].fillna(0).astype(np.float32)
X['cr_delta_m'] = df_win['cr_slope'].fillna(0).astype(np.float32)
X['cr_clust'] = df_win['cr_cluster_ratio'].fillna(0).astype(np.float32)
X['cr_cv'] = df_win['cr_cv'].fillna(0).astype(np.float32)
X['meas_dens'] = df_win['meas_dens'].fillna(0).astype(np.float32)

ci = df_win['cr_mean_interval_hours'].fillna(24)
X['long_gap'] = (ci > 12).astype(np.float32)
X['one_cr'] = (df_win['n_cr_measurements'] <= 1).astype(np.float32)
X['rising'] = (df_win['cr_slope'] > 0).fillna(0).astype(np.float32)
X['falling'] = (df_win['cr_slope'] < 0).fillna(0).astype(np.float32)

# Time features: eICU has no absolute timestamps — use offsets mod 24 as proxy
lm_hours = df_win['landmark_hours']
X['hour_lm'] = (lm_hours % 24).astype(np.float32)
X['night'] = ((lm_hours % 24 >= 20) | (lm_hours % 24 < 8)).astype(np.float32)
X['wknd'] = 0.0  # no calendar info in eICU
X['biz_hr'] = ((lm_hours % 24 >= 8) & (lm_hours % 24 < 18)).astype(np.float32)

X = X.fillna(0)
y = df_win['outcome_kdigo23'].values.astype(int)
hosp = df_win['hospitalid'].values

log(f"  Features: {X.shape[1]} cols ({len(M_COLS)} M)")
log(f"  Non-M: {[c for c in X.columns if c not in M_COLS]}")
log(f"  M: {M_COLS}")
log(f"  eICU time features use offset mod 24 as proxy")
log(f"  Feature engineering: {time.time()-t3:.0f}s")

# ============================================================
# STEP P1.4: Time split (80/20 by hospitalid)
# ============================================================
log("\n" + "=" * 70)
log("P1.4: Time split (by hospitalid, 80/20)")
log("=" * 70)

# Sort stays by hospitalid as proxy for chronological ordering
unique_stays = df_win[['patientunitstayid','hospitalid']].drop_duplicates()
unique_stays = unique_stays.sort_values('hospitalid')
stay_order = unique_stays['patientunitstayid'].values
n_stays = len(stay_order)

# 80/20 split (no train needed — frozen models)
ref_stays = set(stay_order[:int(n_stays * 0.8)])
test_stays = set(stay_order[int(n_stays * 0.8):])
df_win['split'] = df_win['patientunitstayid'].apply(
    lambda x: 'test' if x in test_stays else 'ref')

n_test = (df_win['split'] == 'test').sum()
n_ref = (df_win['split'] == 'ref').sum()
log(f"  Reference: {n_ref:,} windows ({len(ref_stays):,} stays)")
log(f"  Test:      {n_test:,} windows ({len(test_stays):,} stays)")

# Patient weights (for patient-weighted Brier)
nw = df_win.groupby('patientunitstayid').size().to_dict()
df_win['pw'] = 1.0 / df_win['patientunitstayid'].map(nw)

# ============================================================
# STEP P1.5: Apply frozen MIMIC models
# ============================================================
log("\n" + "=" * 70)
log("P1.5: Apply frozen MIMIC models on eICU dynamic test")
log("=" * 70)

t5 = time.time()

m1d = joblib.load(f"{MODEL_DIR}/model1_frozen.pkl")
m2d = joblib.load(f"{MODEL_DIR}/model2_frozen.pkl")

def align_features(X_src, feat_list):
    out = pd.DataFrame(0, index=X_src.index, columns=feat_list)
    for c in feat_list:
        if c in X_src.columns:
            out[c] = X_src[c].values
    return out.values

test_mask = df_win['split'] == 'test'
X_test = X.loc[test_mask]
y_test = y[test_mask]
w_test = df_win.loc[test_mask, 'pw'].values

X1 = m1d['scaler'].transform(align_features(X_test, m1d['features']))
X2 = m2d['scaler'].transform(align_features(X_test, m2d['features']))

p1 = m1d['model'].predict_proba(X1)[:, 1]
p2 = m2d['model'].predict_proba(X2)[:, 1]

auc1 = roc_auc_score(y_test, p1)
auc2 = roc_auc_score(y_test, p2)
bs1_uw = brier_score_loss(y_test, p1)
bs2_uw = brier_score_loss(y_test, p2)

# Patient-weighted Brier
bs1_w = np.average((y_test - p1)**2, weights=w_test)
bs2_w = np.average((y_test - p2)**2, weights=w_test)

delta_unw = bs2_uw - bs1_uw
delta_w = bs2_w - bs1_w

log(f"  Test windows: {test_mask.sum():,} from {len(test_stays):,} stays")
log(f"  Model 1 (No M): AUROC={auc1:.4f}  Brier={bs1_uw:.4f}  Brier(w)={bs1_w:.4f}")
log(f"  Model 2 (+M):   AUROC={auc2:.4f}  Brier={bs2_uw:.4f}  Brier(w)={bs2_w:.4f}")
log(f"  ΔBrier (uw) = {delta_unw:.6f}")
log(f"  ΔBrier (w)  = {delta_w:.6f}")

# Model 3 (M-only) for completeness
m3d = joblib.load(f"{MODEL_DIR}/model3_frozen.pkl")
X3 = m3d['scaler'].transform(align_features(X_test, m3d['features']))
p3 = m3d['model'].predict_proba(X3)[:, 1]
auc3 = roc_auc_score(y_test, p3)
bs3_w = np.average((y_test - p3)**2, weights=w_test)
log(f"  Model 3 (M-only): AUROC={auc3:.4f}  Brier(w)={bs3_w:.4f}")

log(f"  Prediction time: {time.time()-t5:.0f}s")

# ============================================================
# STEP P1.6: Patient-level Bootstrap (1000 iterations)
# ============================================================
log("\n" + "=" * 70)
log("P1.6: Patient-level Bootstrap (1000 iterations)")
log("=" * 70)

t6 = time.time()

# Get unique stays in test set
test_stay_ids = df_win.loc[test_mask, 'patientunitstayid'].unique()
n_test_stays = len(test_stay_ids)

# For bootstrap: we need (y, p1, p2, w) per window for each test stay
# Sample STAYS (not windows) with replacement
deltas = np.zeros(1000)
deltas_uw = np.zeros(1000)

for b in range(1000):
    # Sample stays with replacement
    boot_stays = np.random.choice(test_stay_ids, size=n_test_stays, replace=True)
    
    # Collect all windows for sampled stays
    boot_windows = []
    for sid in boot_stays:
        stay_mask = (df_win.loc[test_mask, 'patientunitstayid'] == sid)
        boot_windows.append(stay_mask.values)
    boot_mask = np.any(np.column_stack(boot_windows), axis=1)
    
    yb = y_test[boot_mask]
    p1b = p1[boot_mask]
    p2b = p2[boot_mask]
    wb = w_test[boot_mask]
    
    # Renormalize patient weights for this bootstrap sample
    # Each stay in the bootstrap may appear multiple times — weight = 1/(n_windows * n_appearances)
    # For simplicity, use the total count: w_i_boot = w_i_orig / (n_stay_boot / n_stay_orig)
    # But for Brier we just need weighted average: simpler approach
    bs1_b = np.average((yb - p1b)**2, weights=wb)
    bs2_b = np.average((yb - p2b)**2, weights=wb)
    deltas[b] = bs2_b - bs1_b
    
    # Unweighted version too
    bs1_ub = np.mean((yb - p1b)**2)
    bs2_ub = np.mean((yb - p2b)**2)
    deltas_uw[b] = bs2_ub - bs1_ub
    
    if b % 250 == 249:
        log(f"    {b+1}/1000 ({time.time()-t6:.0f}s)")

ci_w_lo, ci_w_hi = np.percentile(deltas, [2.5, 97.5])
p_w = 2 * min((deltas <= 0).mean(), (deltas >= 0).mean())

ci_uw_lo, ci_uw_hi = np.percentile(deltas_uw, [2.5, 97.5])
p_uw = 2 * min((deltas_uw <= 0).mean(), (deltas_uw >= 0).mean())

log(f"\n  Bootstrap results (1000 iterations, patient-level):")
log(f"    Weighted:")
log(f"      ΔBrier(w) mean = {deltas.mean():.6f}")
log(f"      95% CI = [{ci_w_lo:.6f}, {ci_w_hi:.6f}]")
log(f"      2-sided P = {p_w:.4f}")
log(f"    Unweighted:")
log(f"      ΔBrier mean = {deltas_uw.mean():.6f}")
log(f"      95% CI = [{ci_uw_lo:.6f}, {ci_uw_hi:.6f}]")
log(f"      2-sided P = {p_uw:.4f}")

log(f"  Bootstrap time: {time.time()-t6:.0f}s")

# ============================================================
# FINAL P1 SUMMARY
# ============================================================
log(f"\n{'='*70}")
log(f"PRIORITY 1 COMPLETE — eICU Dynamic Landmark Analysis")
log(f"{'='*70}")
log(f"  eICU dynamic cohort:")
log(f"    Windows: {len(df_win):,} from {df_win['patientunitstayid'].nunique():,} stays")
log(f"    Test windows: {test_mask.sum():,}")
log(f"    Outcome rate: {y.mean()*100:.2f}% (test: {y_test.mean()*100:.2f}%)")
log(f"  Model comparison (test, patient-weighted):")
log(f"    M1 (No M):  AUROC={auc1:.4f}  Brier(w)={bs1_w:.4f}")
log(f"    M2 (+M):    AUROC={auc2:.4f}  Brier(w)={bs2_w:.4f}")
log(f"    M3 (M-only): AUROC={auc3:.4f}  Brier(w)={bs3_w:.4f}")
log(f"    ΔBrier(w)  = {delta_w:.6f}  95%CI=[{ci_w_lo:.6f},{ci_w_hi:.6f}]  P={p_w:.4f}")
log(f"    ΔBrier(uw) = {delta_unw:.6f}  95%CI=[{ci_uw_lo:.6f},{ci_uw_hi:.6f}]  P={p_uw:.4f}")
log(f"  Go/No-Go:")
if abs(delta_w) < 0.005:
    log(f"    ΔBrier(w) magnitude < 0.005 → CONSISTENT with MIMIC (near-zero)")
    log(f"    → Strongly supports conditional redundancy conclusion")
else:
    log(f"    |ΔBrier(w)| = {abs(delta_w):.4f} > 0.005 → LARGER than MIMIC")
    log(f"    → May indicate time/DB-dependent measurement value")
log(f"  Total time: {(time.time()-T0)/60:.1f}min")
log(f"  Log saved to: {LOG_PATH}")

# Save results for downstream use
np.savez(f"{OUT_DIR}/phase4_p1_results.npz",
         y_test=y_test, p1=p1, p2=p2, p3=p3,
         w_test=w_test, hosp_test=hosp[test_mask.values],
         deltas_w=deltas, deltas_uw=deltas_uw,
         delta_w=delta_w, delta_unw=delta_unw,
         auc1=auc1, auc2=auc2, bs1_w=bs1_w, bs2_w=bs2_w)
log(f"  Predictions saved to phase4_p1_results.npz")
