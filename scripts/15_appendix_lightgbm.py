"""
A4: LightGBM replication of core M1/M2/M3 comparison
MIMIC train + freeze -> eICU dynamic landmark evaluation
Compare with Logistic regression results
"""
import sys, os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.dirname(_SCRIPT_DIR) if os.path.basename(_SCRIPT_DIR) in ("scripts", "support") else _SCRIPT_DIR
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)
from paths import DATA_DIR, MIMIC_DB, EICU_DB, MODEL_DIR, PHASE4_P1_RESULTS_NPZ
import duckdb, pandas as pd, numpy as np, time, os, warnings, pickle
from sklearn.metrics import roc_auc_score, brier_score_loss
import lightgbm as lgb
warnings.filterwarnings('ignore')

DB_PATH = MIMIC_DB
EICU_DB = EICU_DB
OUT_DIR = DATA_DIR
LOG_PATH = f"{OUT_DIR}/phase4_a4_log.txt"
os.makedirs(OUT_DIR, exist_ok=True)
np.random.seed(42)
T0 = time.time()

def log(msg):
    try: print(msg, flush=True)
    except: pass
    with open(LOG_PATH, 'a', encoding='utf-8') as f: f.write(msg + '\n')

# ===================================================================
# PART 1: MIMIC LightGBM train + freeze
# ===================================================================
log("=" * 70)
log("PART 1: MIMIC LightGBM Training + Freeze")
log("=" * 70)
t1 = time.time()

con = duckdb.connect(DB_PATH, read_only=True)
df = con.execute("SELECT * FROM window_features").df()
con.close()

# Chronological 60/20/20 split
sl = sorted(df['stay_id'].unique(), key=lambda s: df[df['stay_id']==s]['icu_intime'].min())
n = len(sl)
tr_s = set(sl[:int(n*.6)]); va_s = set(sl[int(n*.6):int(n*.8)]); te_s = set(sl[int(n*.8):])
df['split'] = df['stay_id'].apply(lambda x: 'train' if x in tr_s else ('val' if x in va_s else 'test'))
tr_va = df['split'] != 'test'
te = df['split'] == 'test'

nw = df.groupby('stay_id').size().to_dict()
df['pw'] = 1.0 / df['stay_id'].map(nw)

# Features (23 cols: 12 non-M + 11 M) — same as corrected freeze_models.py
X = pd.DataFrame(index=df.index, dtype=np.float32)
X['age'] = df['age'].astype(np.float32)
X['gender'] = (df['gender'] == 'F').astype(np.float32)
X['cr_baseline'] = df['baseline_cr_value'].astype(np.float32)
X['cr_current'] = df['current_cr'].astype(np.float32)
X['cr_ratio'] = (df['current_cr'] / df['baseline_cr_value'].clip(0.1)).astype(np.float32)
X['cr_delta'] = (df['current_cr'] - df['baseline_cr_value']).astype(np.float32)
X['cr_slope'] = (df['cr_last_obs'] - df['cr_first_obs']).astype(np.float32)
X['cr_min'] = df['cr_min_obs'].astype(np.float32)
X['cr_max'] = df['cr_max_obs'].astype(np.float32)
X['cr_mean'] = df['cr_mean_obs'].astype(np.float32)
X['cr_std'] = df['cr_std_obs'].astype(np.float32)
X['kdigo'] = df['kdigo_stage'].astype(np.float32)

M = ['n_cr_m', 'hrs_last', 'cr_span', 'cr_intvl', 'meas_dens', 'long_gap',
     'one_cr', 'hour_lm', 'night', 'wknd', 'biz_hr']
X['n_cr_m'] = df['n_cr_measurements'].fillna(0).astype(np.float32)
X['hrs_last'] = df['hours_since_last_cr'].fillna(24).astype(np.float32)
X['cr_span'] = df['cr_time_span_hours'].fillna(0).astype(np.float32)
X['cr_intvl'] = df['cr_mean_interval_hours'].fillna(24).astype(np.float32)
X['meas_dens'] = (df['n_cr_measurements'] / df['cr_time_span_hours'].clip(1)).fillna(0).astype(np.float32)
X['long_gap'] = (df['cr_mean_interval_hours'].fillna(0) > 12).astype(np.float32)
X['one_cr'] = (df['n_cr_measurements'] <= 1).astype(np.float32)
df['lm_dt'] = pd.to_datetime(df['landmark_time'])
X['hour_lm'] = df['lm_dt'].dt.hour.astype(np.float32)
X['night'] = ((df['lm_dt'].dt.hour >= 20) | (df['lm_dt'].dt.hour < 8)).astype(np.float32)
X['wknd'] = (df['lm_dt'].dt.dayofweek >= 5).astype(np.float32)
X['biz_hr'] = ((df['lm_dt'].dt.hour >= 8) & (df['lm_dt'].dt.hour < 18)).astype(np.float32)
X = X.fillna(0)

non_M_cols = [c for c in X.columns if c not in M]
y_all = df['outcome_kdigo23'].values
pw_all = df['pw'].values

log(f"  Features: {X.shape[1]} ({len(non_M_cols)} non-M + {len(M)} M)")
log(f"  Train+val: {tr_va.sum():,}  Test: {te.sum():,}")
log(f"  Outcome rate: {y_all.mean()*100:.1f}%")

# ---- LightGBM defaults (no tuning) ----
lgb_params = {
    'objective': 'binary', 'metric': 'auc', 'boosting': 'gbdt',
    'num_leaves': 31, 'learning_rate': 0.05, 'feature_fraction': 0.8,
    'bagging_fraction': 0.8, 'bagging_freq': 5,
    'verbose': -1, 'random_state': 42, 'n_jobs': -1,
    'min_data_in_leaf': 50, 'max_depth': 7,
}

X_tr = X.loc[tr_va]
X_te = X.loc[te]
y_tr = y_all[tr_va]
y_te = y_all[te]

# --- M1: non-M ---
log(f"\n  Training M1 (LightGBM, {len(non_M_cols)} features)...")
Xm1_tr = X_tr[non_M_cols].values
Xm1_te = X_te[non_M_cols].values
m1_gbm = lgb.LGBMClassifier(**lgb_params, n_estimators=200)
m1_gbm.fit(Xm1_tr, y_tr)
p1_gbm = m1_gbm.predict_proba(Xm1_te)[:, 1]
auc1 = roc_auc_score(y_te, p1_gbm)
bs1w = np.average((y_te - p1_gbm)**2, weights=pw_all[te])
log(f"  M1 (non-M): AUROC={auc1:.4f}  Brier(w)={bs1w:.4f}")

# --- M2: all 23 ---
log(f"  Training M2 (LightGBM, {X.shape[1]} features)...")
Xm2_tr = X_tr.values
Xm2_te = X_te.values
m2_gbm = lgb.LGBMClassifier(**lgb_params, n_estimators=200)
m2_gbm.fit(Xm2_tr, y_tr)
p2_gbm = m2_gbm.predict_proba(Xm2_te)[:, 1]
auc2 = roc_auc_score(y_te, p2_gbm)
bs2w = np.average((y_te - p2_gbm)**2, weights=pw_all[te])
log(f"  M2 (non-M+M): AUROC={auc2:.4f}  Brier(w)={bs2w:.4f}")

# --- M3: M-only ---
log(f"  Training M3 (LightGBM, {len(M)} features)...")
Xm3_tr = X_tr[M].values
Xm3_te = X_te[M].values
m3_gbm = lgb.LGBMClassifier(**lgb_params, n_estimators=200)
m3_gbm.fit(Xm3_tr, y_tr)
p3_gbm = m3_gbm.predict_proba(Xm3_te)[:, 1]
auc3 = roc_auc_score(y_te, p3_gbm)
bs3w = np.average((y_te - p3_gbm)**2, weights=pw_all[te])
log(f"  M3 (M only): AUROC={auc3:.4f}  Brier(w)={bs3w:.4f}")

delta_gbm = bs2w - bs1w
log(f"  Delta Brier(w) = {delta_gbm:+.6f}")

# Bootstrap (patient-level, 1000 reps)
t_ids = df.loc[te, 'stay_id'].unique()
n_s = len(t_ids)
BD_gbm = np.zeros(1000)
for b in range(1000):
    bs = np.random.choice(t_ids, n_s, replace=True)
    bm = df.loc[te, 'stay_id'].isin(bs).values
    yb = y_te[bm]; p1b = p1_gbm[bm]; p2b = p2_gbm[bm]; wb = pw_all[te][bm]
    BD_gbm[b] = np.average((yb - p2b)**2, weights=wb) - np.average((yb - p1b)**2, weights=wb)

ci_lo, ci_hi = np.percentile(BD_gbm, [2.5, 97.5])
pv = 2 * min((BD_gbm <= 0).mean(), (BD_gbm >= 0).mean())
log(f"  Bootstrap: mean={BD_gbm.mean():+.6f}  95%CI=[{ci_lo:+.6f},{ci_hi:+.6f}]  P={pv:.4f}")

# Freeze
log(f"\n  Freezing LightGBM models...")
with open(f"{OUT_DIR}/lgb_model1.pkl", 'wb') as f: pickle.dump({'model': m1_gbm, 'features': non_M_cols}, f)
with open(f"{OUT_DIR}/lgb_model2.pkl", 'wb') as f: pickle.dump({'model': m2_gbm, 'features': list(X.columns)}, f)
with open(f"{OUT_DIR}/lgb_model3.pkl", 'wb') as f: pickle.dump({'model': m3_gbm, 'features': M}, f)
log(f"  Time: {time.time()-t1:.0f}s")

# ===================================================================
# PART 2: eICU dynamic landmark — frozen LightGBM
# ===================================================================
log(f"\n{'='*70}")
log(f"PART 2: eICU Dynamic Landmark — Frozen LightGBM")
log(f"{'='*70}")
t2 = time.time()

con = duckdb.connect(EICU_DB)
eligible = con.execute("""
    SELECT e.patientunitstayid, e.gender, e.age, e.hospitalid, b.baseline_cr
    FROM eicu_eligible e JOIN eicu_bl b ON e.patientunitstayid = b.patientunitstayid
""").df()

cr_all = con.execute("""
    SELECT patientunitstayid, cr_offset_minutes, valuenum
    FROM cr_eicu
    WHERE cr_offset_minutes >= 0 AND valuenum > 0 AND valuenum < 100
    ORDER BY patientunitstayid, cr_offset_minutes
""").df()
con.close()

stays_with_obs = set(cr_all[cr_all['cr_offset_minutes'] <= 1440]['patientunitstayid'])
eligible = eligible[eligible['patientunitstayid'].isin(stays_with_obs)]
log(f"  Eligible stays with Cr in [0,24h]: {len(eligible):,}")

pids = cr_all['patientunitstayid'].values
offsets = cr_all['cr_offset_minutes'].values
values = cr_all['valuenum'].values
uniq_pids, starts, counts = np.unique(pids, return_index=True, return_counts=True)
cr_dict = {}
for i, pid in enumerate(uniq_pids):
    s, e = starts[i], starts[i] + counts[i]
    cr_dict[pid] = (offsets[s:e], values[s:e])

# Sliding windows
STEP = 360
MAX_LM = 7 * 24 * 60
log("  Building sliding windows...")
all_windows = []
report_every = max(len(eligible) // 20, 1)
valid_count = 0; skip_kdigo2 = 0; skip_no_cr = 0

for i, row in enumerate(eligible.itertuples()):
    pid = row.patientunitstayid; bl_cr = row.baseline_cr
    if pid not in cr_dict: skip_no_cr += 1; continue
    t = 1440
    while t <= MAX_LM:
        o, v = cr_dict[pid]
        win_mask = (o >= t - 1440) & (o < t)
        cr_in_win = v[win_mask]
        if len(cr_in_win) == 0: t += STEP; continue
        cr_cur = v[o < t][-1] if (o < t).any() else cr_in_win[-1]
        cr_rat = cr_cur / max(bl_cr, 0.1)
        kd = 0
        if cr_rat >= 3.0 or cr_cur >= 4.0: kd = 3
        elif cr_rat >= 2.0: kd = 2
        elif cr_rat >= 1.5 or (cr_rat >= 1.0 and cr_cur - bl_cr >= 0.3): kd = 1

        fwd = o[(o >= t) & (o < t + 1440)]
        outcome = 0
        if len(fwd) > 0:
            fwd_v = v[(o >= t) & (o < t + 1440)]
            fwd_rat = fwd_v / max(bl_cr, 0.1)
            outcome = int(((fwd_rat >= 2.0) | (fwd_v >= 4.0)).any())

        if kd >= 2: t += STEP; skip_kdigo2 += 1; continue

        no = len(cr_in_win)
        c_min = cr_in_win.min(); c_max = cr_in_win.max(); c_mean = cr_in_win.mean()
        if no >= 2:
            c_std = cr_in_win.std(); c_first = cr_in_win[0]; c_last = cr_in_win[-1]
            o_win = o[win_mask]; h_last = max(0, (t - o_win[-1]) / 60.0)
            span = (o_win[-1] - o_win[0]) / 60.0; ival = span / (no - 1) if no > 1 else 24.0
            dens = no / max(span, 1.0); slope = c_last - c_first
        else:
            c_min = c_max = c_mean = cr_cur; c_std = 0.0; c_first = c_last = cr_cur
            h_last = 24.0; span = 0.0; ival = 24.0; dens = 0.0; slope = 0.0

        all_windows.append([pid, row.gender, row.age, row.hospitalid, bl_cr, cr_cur, cr_rat,
            cr_cur - bl_cr, kd, outcome, no, h_last, span, ival, c_min, c_max, c_mean, c_std,
            c_first, c_last, 0.0, slope, dens, 0.0, t, t / 60.0])
        valid_count += 1; t += STEP
    if (i + 1) % report_every == 0:
        log(f"    {i+1:,}/{len(eligible):,} ({(i+1)/len(eligible)*100:.0f}%), {valid_count:,} wins, {time.time()-t2:.0f}s")

cols = ['patientunitstayid', 'gender', 'age', 'hospitalid', 'baseline_cr',
        'cr_current', 'cr_ratio', 'cr_delta', 'kdigo_stage', 'outcome_kdigo23',
        'n_cr_m', 'hrs_last', 'cr_span', 'cr_intvl',
        'cr_min_obs', 'cr_max_obs', 'cr_mean_obs', 'cr_std_obs',
        'cr_first_obs', 'cr_last_obs', 'cr_cluster_ratio', 'cr_slope', 'meas_dens', 'cr_cv',
        'landmark_minutes', 'landmark_hours']
df_win = pd.DataFrame(all_windows, columns=cols)
log(f"  Generated {len(df_win):,} windows from {df_win['patientunitstayid'].nunique():,} stays")
log(f"  Outcome rate: {df_win['outcome_kdigo23'].mean()*100:.2f}%")
log(f"  Skipped: {skip_kdigo2} KDIGO>=2 windows")
log(f"  Time: {time.time()-t2:.0f}s")

# Features (same 23 cols as MIMIC)
log("  Building feature matrix...")
X_eicu = pd.DataFrame(index=df_win.index, dtype=np.float32)
X_eicu['age'] = df_win['age'].astype(np.float32)
X_eicu['gender'] = (df_win['gender'].str.upper() == 'FEMALE').astype(np.float32)
X_eicu['cr_baseline'] = df_win['baseline_cr'].astype(np.float32)
X_eicu['cr_current'] = df_win['cr_current'].astype(np.float32)
X_eicu['cr_ratio'] = df_win['cr_ratio'].astype(np.float32)
X_eicu['cr_delta'] = df_win['cr_delta'].astype(np.float32)
X_eicu['cr_slope'] = df_win['cr_slope'].astype(np.float32)
X_eicu['cr_min'] = df_win['cr_min_obs'].astype(np.float32)
X_eicu['cr_max'] = df_win['cr_max_obs'].astype(np.float32)
X_eicu['cr_mean'] = df_win['cr_mean_obs'].astype(np.float32)
X_eicu['cr_std'] = df_win['cr_std_obs'].astype(np.float32)
X_eicu['kdigo'] = df_win['kdigo_stage'].astype(np.float32)

X_eicu['n_cr_m'] = df_win['n_cr_m'].fillna(0).astype(np.float32)
X_eicu['hrs_last'] = df_win['hrs_last'].fillna(24).astype(np.float32)
X_eicu['cr_span'] = df_win['cr_span'].fillna(0).astype(np.float32)
X_eicu['cr_intvl'] = df_win['cr_intvl'].fillna(24).astype(np.float32)
X_eicu['meas_dens'] = df_win['meas_dens'].fillna(0).astype(np.float32)
ci = df_win['cr_intvl'].fillna(24)
X_eicu['long_gap'] = (ci > 12).astype(np.float32)
X_eicu['one_cr'] = (df_win['n_cr_m'] <= 1).astype(np.float32)
lmh = df_win['landmark_hours']
X_eicu['hour_lm'] = (lmh % 24).astype(np.float32)
X_eicu['night'] = ((lmh % 24 >= 20) | (lmh % 24 < 8)).astype(np.float32)
X_eicu['wknd'] = 0.0
X_eicu['biz_hr'] = ((lmh % 24 >= 8) & (lmh % 24 < 18)).astype(np.float32)
X_eicu = X_eicu.fillna(0)
y_eicu = df_win['outcome_kdigo23'].values.astype(int)
hosp_eicu = df_win['hospitalid'].values

log(f"  Features: {X_eicu.shape[1]} cols, outcome rate={y_eicu.mean()*100:.2f}%")

# Split: same 80/20 by hospitalid
ustays = df_win[['patientunitstayid', 'hospitalid']].drop_duplicates().sort_values('hospitalid')
order = ustays['patientunitstayid'].values
n_s_all = len(order)
test_s = set(order[int(n_s_all * 0.8):])
is_test = df_win['patientunitstayid'].isin(test_s).values

ow = df_win.groupby('patientunitstayid').size().to_dict()
pw_eicu = 1.0 / df_win['patientunitstayid'].map(ow).values

yt = y_eicu[is_test]; wt = pw_eicu[is_test]
log(f"  Test: {is_test.sum():,} windows from {len(test_s):,} stays")

# Apply frozen LightGBM models
def align_cols(X_src, flist):
    out = np.zeros((len(X_src), len(flist)), dtype=np.float32)
    for j, c in enumerate(flist):
        if c in X_src.columns: out[:, j] = X_src[c].values
        else: out[:, j] = 0.0
    return out

Xt = X_eicu.loc[is_test]
X1l = align_cols(Xt, non_M_cols)
X2l = align_cols(Xt, list(X.columns))
X3l = align_cols(Xt, M)

p1_l = m1_gbm.predict_proba(X1l)[:, 1]
p2_l = m2_gbm.predict_proba(X2l)[:, 1]
p3_l = m3_gbm.predict_proba(X3l)[:, 1]

a1l = roc_auc_score(yt, p1_l); a2l = roc_auc_score(yt, p2_l); a3l = roc_auc_score(yt, p3_l)
bs1l = np.average((yt - p1_l)**2, weights=wt)
bs2l = np.average((yt - p2_l)**2, weights=wt)
bs3l = np.average((yt - p3_l)**2, weights=wt)
dl = bs2l - bs1l

log(f"\n  LightGBM on eICU dynamic:")
log(f"  M1(noM): AUROC={a1l:.4f} Brier(w)={bs1l:.4f}")
log(f"  M2(+M):  AUROC={a2l:.4f} Brier(w)={bs2l:.4f}")
log(f"  M3(M):   AUROC={a3l:.4f} Brier(w)={bs3l:.4f}")
log(f"  Delta Brier(w) = {dl:+.6f}")

# Bootstrap
t_ids_l = df_win.loc[is_test, 'patientunitstayid'].unique()
n_s_l = len(t_ids_l)
BD_l = np.zeros(1000)
for b in range(1000):
    bs_p = np.random.choice(t_ids_l, n_s_l, replace=True)
    bm = df_win.loc[is_test, 'patientunitstayid'].isin(bs_p).values
    yb = yt[bm]; p1b = p1_l[bm]; p2b = p2_l[bm]; wb = wt[bm]
    BD_l[b] = np.average((yb - p2b)**2, weights=wb) - np.average((yb - p1b)**2, weights=wb)

ci_lo_l, ci_hi_l = np.percentile(BD_l, [2.5, 97.5])
pv_l = 2 * min((BD_l <= 0).mean(), (BD_l >= 0).mean())
log(f"  Bootstrap: mean={BD_l.mean():+.6f} 95%CI=[{ci_lo_l:.6f},{ci_hi_l:.6f}] P={pv_l:.4f}")

# ===================================================================
# PART 3: Logistic vs LightGBM comparison
# ===================================================================
log(f"\n{'='*70}")
log(f"PART 3: Logistic Regression vs LightGBM Comparison")
log(f"{'='*70}")

# Logistic numbers from freeze_models re-run
log_mimic = {'M1_AUC': 0.9340, 'M2_AUC': 0.9321, 'M3_AUC': 0.5600}
# eICU logistic from phase4_p1 rerun
log_eicu = {'M1_AUC': 0.9027, 'M2_AUC': 0.9071, 'M3_AUC': 0.6806,
            'Delta': -0.000136, 'CI_lo': -0.000180, 'CI_hi': -0.000092}

log(f"\n  {'='*80}")
log(f"  {'Model':15s} {'Logistic':>12s} {'LightGBM':>12s} {'Delta':>12s}")
log(f"  {'-'*80}")

log(f"  {'MIMIC M1 AUC':15s} {log_mimic['M1_AUC']:>12.4f} {auc1:>12.4f} {auc1-log_mimic['M1_AUC']:>+12.4f}")
log(f"  {'MIMIC M2 AUC':15s} {log_mimic['M2_AUC']:>12.4f} {auc2:>12.4f} {auc2-log_mimic['M2_AUC']:>+12.4f}")
log(f"  {'MIMIC M3 AUC':15s} {log_mimic['M3_AUC']:>12.4f} {auc3:>12.4f} {auc3-log_mimic['M3_AUC']:>+12.4f}")
log(f"  {'eICU M1 AUC':15s} {log_eicu['M1_AUC']:>12.4f} {a1l:>12.4f} {a1l-log_eicu['M1_AUC']:>+12.4f}")
log(f"  {'eICU M2 AUC':15s} {log_eicu['M2_AUC']:>12.4f} {a2l:>12.4f} {a2l-log_eicu['M2_AUC']:>+12.4f}")
log(f"  {'eICU M3 AUC':15s} {log_eicu['M3_AUC']:>12.4f} {a3l:>12.4f} {a3l-log_eicu['M3_AUC']:>+12.4f}")

log(f"\n  {'MIMIC delta(w)':15s} {0.000097:>+12.6f} {delta_gbm:>+12.6f}")
log(f"  {'eICU delta(w)':15s} {log_eicu['Delta']:>+12.6f} {dl:>+12.6f}")

log(f"\n  KEY QUESTION: Does LightGBM extract incremental value where LR could not?")
log(f"  MIMIC: LR delta={0.000097:+.4f}  LGB delta={delta_gbm:+.4f}")
log(f"  eICU:  LR delta={log_eicu['Delta']:+.4f}  LGB delta={dl:+.4f}")

if abs(delta_gbm) < 0.002 and abs(dl) < 0.002:
    log(f"  CONCLUSION: LightGBM confirms near-zero incremental value.")
    log(f"  Nonlinear modeling does not unlock additional predictive signal from pure metadata.")
else:
    log(f"  CONCLUSION: LightGBM shows larger deltas than LR — incremental value depends on model class.")

log(f"\n  Total time: {(time.time()-T0)/60:.1f}min")
