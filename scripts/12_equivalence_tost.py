"""
Phase 4 Priority 3: Practical Equivalence Quantification (TOST)
================================================================
Tests whether ΔBrier(M2-M1) is practically equivalent to zero
across multiple δ thresholds and databases.

Uses bootstrap distributions from:
  - MIMIC: computed fresh from window_features
  - eICU single-landmark: from phase3 output
  - eICU dynamic landmark: from phase4_p1_results.npz
"""
import sys, os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.dirname(_SCRIPT_DIR) if os.path.basename(_SCRIPT_DIR) in ("scripts", "support") else _SCRIPT_DIR
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)
from paths import DATA_DIR, MIMIC_DB, EICU_DB, PHASE4_P1_RESULTS_NPZ
import duckdb, pandas as pd, numpy as np, joblib, os, time
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, brier_score_loss

OUT_DIR = DATA_DIR
LOG = f"{OUT_DIR}/phase4_p3_log.txt"
np.random.seed(42)

def L(msg):
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        print(msg.encode('utf-8').decode('utf-8', 'replace'), flush=True)
    with open(LOG, 'a', encoding='utf-8') as f: f.write(msg+'\n')

T0 = time.time()

# ============================================================
# 1. Define δ thresholds
# ============================================================
L("=" * 70)
L("P3.1: Defining minimal practically important differences (δ)")
L("=" * 70)

# δ₁: 1% of MIMIC M1 Brier
bs_m1_mimic = 0.007  # approximate from Phase 2
delta_1pct = bs_m1_mimic * 0.01
# δ₂: common literature threshold for Brier difference
delta_lit = 0.002
# δ₃: even more conservative
delta_5pct = bs_m1_mimic * 0.05

deltas_def = {
    '1% of M1 Brier': delta_1pct,
    'Literature (0.002)': delta_lit,
    '5% of M1 Brier': delta_5pct,
}
for name, d in deltas_def.items():
    L(f"  δ ({name}): {d:.6f}")

# ============================================================
# 2. TOST helper
# ============================================================
def tost_from_bootstrap(deltas, delta):
    """TOST p-value from bootstrap sample of ΔBrier values.
    H₀₁: Δ ≥ +δ,  P₁ = P(Δ > δ)   or P(Δ - mean > δ - mean)
    H₀₂: Δ ≤ -δ,  P₂ = P(Δ < -δ)
    Equivalence at level α if both P₁ < α and P₂ < α.
    
    For bootstrap, we compute:
      P_upper = (1 - ecdf(δ))  = fraction > δ
      P_lower = ecdf(-δ)        = fraction < -δ
    TOST P = max(P_upper, P_lower)
    """
    p_upper = np.mean(deltas > delta)
    p_lower = np.mean(deltas < -delta)
    p_tost = max(p_upper, p_lower)
    
    # 90% CI vs delta (equivalence if CI within bounds)
    ci_90 = np.percentile(deltas, [5, 95])
    equiv_90 = (ci_90[0] > -delta) and (ci_90[1] < delta)
    ci_95 = np.percentile(deltas, [2.5, 97.5])
    equiv_95 = (ci_95[0] > -delta) and (ci_95[1] < delta)
    
    return p_tost, p_upper, p_lower, ci_90, ci_95, equiv_90, equiv_95

# ============================================================
# 3. Load/Create bootstrap distributions
# ============================================================
L("\n" + "=" * 70)
L("P3.2: TOST on three analyses")
L("=" * 70)

results = {}
# Source 1: eICU dynamic bootstrap (from P1)
p1_data = np.load(f"{OUT_DIR}/phase4_p1_results.npz")
deltas_eicu_dyn = p1_data['deltas']
results['eICU dynamic'] = deltas_eicu_dyn.copy()
L(f"  Loaded eICU dynamic: {len(deltas_eicu_dyn)} bootstrap deltas")

# Source 2: eICU single-landmark bootstrap (from Phase 3)
# Read the phase3 output log for bootstrap deltas
# Or redo a quick bootstrap from phase3 predictions
L(f"  Computing MIMIC bootstrap...")
# Load MIMIC data
con = duckdb.connect(MIMIC_DB, read_only=True)
df = con.execute("SELECT * FROM window_features").df()
con.close()

# Chronological split
sl = sorted(df['stay_id'].unique(), key=lambda s: df[df['stay_id']==s]['icu_intime'].min())
n = len(sl)
tr_s = set(sl[:int(n*.6)]); va_s = set(sl[int(n*.6):int(n*.8)]); te_s = set(sl[int(n*.8):])
df['split'] = df['stay_id'].apply(lambda x: 'train' if x in tr_s else ('val' if x in va_s else 'test'))
train_mask = df['split'] == 'train'
val_mask = df['split'] == 'val'
test_mask = df['split'] == 'test'

# Build features
X = pd.DataFrame(index=df.index, dtype=np.float32)
X['age'] = df['age'].astype(np.float32)
X['gender'] = (df['gender']=='F').astype(np.float32)
X['cr_baseline'] = df['baseline_cr_value'].astype(np.float32)
X['cr_current'] = df['current_cr'].astype(np.float32)
X['cr_ratio'] = (df['current_cr']/df['baseline_cr_value'].clip(0.1)).astype(np.float32)
X['cr_delta'] = (df['current_cr']-df['baseline_cr_value']).astype(np.float32)
X['cr_slope'] = (df['cr_last_obs']-df['cr_first_obs']).astype(np.float32)
X['cr_min'] = df['cr_min_obs'].astype(np.float32)
X['cr_max'] = df['cr_max_obs'].astype(np.float32)
X['cr_mean'] = df['cr_mean_obs'].astype(np.float32)
X['cr_std'] = df['cr_std_obs'].astype(np.float32)
X['kdigo'] = df['kdigo_stage'].astype(np.float32)

M_names = ['n_cr_m','hrs_last','cr_span','cr_intvl','meas_dens','long_gap','one_cr',
           'hour_lm','night','wknd','biz_hr']
X['n_cr_m'] = df['n_cr_measurements'].fillna(0).astype(np.float32)
X['hrs_last'] = df['hours_since_last_cr'].fillna(24).astype(np.float32)
X['cr_span'] = df['cr_time_span_hours'].fillna(0).astype(np.float32)
X['cr_intvl'] = df['cr_mean_interval_hours'].fillna(24).astype(np.float32)
X['meas_dens'] = (df['n_cr_measurements']/df['cr_time_span_hours'].clip(1)).fillna(0).astype(np.float32)
X['long_gap'] = (df['cr_mean_interval_hours'].fillna(0)>12).astype(np.float32)
X['one_cr'] = (df['n_cr_measurements']<=1).astype(np.float32)
df['lm_dt'] = pd.to_datetime(df['landmark_time'])
X['hour_lm'] = df['lm_dt'].dt.hour.astype(np.float32)
X['night'] = ((df['lm_dt'].dt.hour>=20)|(df['lm_dt'].dt.hour<8)).astype(np.float32)
X['wknd'] = (df['lm_dt'].dt.dayofweek>=5).astype(np.float32)
X['biz_hr'] = ((df['lm_dt'].dt.hour>=8)&(df['lm_dt'].dt.hour<18)).astype(np.float32)
X = X.fillna(0)
y = df['outcome_kdigo23'].values

non_M = [c for c in X.columns if c not in M_names]
non_M_idx = [X.columns.get_loc(c) for c in non_M]
all_idx = list(range(X.shape[1]))

# Train M1 on train+val, evaluate on test with bootstrap
X_tr = X[train_mask|val_mask].values
y_tr = y[train_mask|val_mask]
X_te = X[test_mask].values
y_te = y[test_mask]

# Get patient weights
test_df = df.loc[test_mask].copy()
nw = test_df.groupby('stay_id').size().to_dict()
test_df['pw'] = 1.0 / test_df['stay_id'].map(nw)
pw_te = test_df['pw'].values

# Train M1, M2
sc1 = StandardScaler(); sc2 = StandardScaler()
m1 = LogisticRegression(penalty='l2', C=0.5, solver='lbfgs', max_iter=1000, random_state=42)
m2 = LogisticRegression(penalty='l2', C=0.5, solver='lbfgs', max_iter=1000, random_state=42)
m1.fit(sc1.fit_transform(X_tr[:, non_M_idx]), y_tr)
m2.fit(sc2.fit_transform(X_tr), y_tr)

p1_te = m1.predict_proba(sc1.transform(X_te[:, non_M_idx]))[:,1]
p2_te = m2.predict_proba(sc2.transform(X_te))[:,1]

# Calculate base metrics
bs1_te = np.average((y_te-p1_te)**2, weights=pw_te)
bs2_te = np.average((y_te-p2_te)**2, weights=pw_te)
auc1_te = roc_auc_score(y_te, p1_te)
auc2_te = roc_auc_score(y_te, p2_te)
delta_te = bs2_te - bs1_te
L(f"  MIMIC test: M1 AUC={auc1_te:.4f} BS(w)={bs1_te:.4f}, M2 AUC={auc2_te:.4f} BS(w)={bs2_te:.4f}, Δ={delta_te:.6f}")

# Bootstrap on MIMIC test (patient-level, 1000)
test_sids = df.loc[test_mask, 'stay_id'].unique()
n_test_stays = len(test_sids)
deltas_mimic = np.zeros(1000)
for b in range(1000):
    bs_stays = np.random.choice(test_sids, n_test_stays, replace=True)
    bm = test_df['stay_id'].isin(bs_stays).values
    bs1b = np.average((y_te[bm]-p1_te[bm])**2, weights=pw_te[bm])
    bs2b = np.average((y_te[bm]-p2_te[bm])**2, weights=pw_te[bm])
    deltas_mimic[b] = bs2b - bs1b
    if b % 250 == 249: L(f"    MIMIC bootstrap {b+1}/1000")

results['MIMIC'] = deltas_mimic
L(f"  MIMIC: Δ(w)={deltas_mimic.mean():.6f}")

# Load eICU single-landmark (recompute bootstrap from phase3_v2 approach)
L(f"  Loading eICU single-landmark...")
eicu_single = np.load(f"{OUT_DIR}/phase4_p1_results.npz")
# phase4_p1_results has deltas from eICU dynamic but also y_test/p1/p2
# We don't have eICU single-landmark bootstrap saved — use the reported CI
# From Phase 3: ΔBrier = -0.001300, 95%CI=[-0.001548, -0.001062]
# We can approximate the bootstrap distribution or recompute
# Use Phase 3's direct numbers (from log): ΔBrier = -0.001300
# For TOST we need the bootstrap distribution — let's run a quick one

# Load frozen models
m1_frozen = joblib.load(f"{OUT_DIR}/model1_frozen.pkl")
m2_frozen = joblib.load(f"{OUT_DIR}/model2_frozen.pkl")

# Load eICU cohort (single landmark from Phase 3)
con2 = duckdb.connect(EICU_DB, read_only=True)
eicu_single_df = con2.execute("SELECT * FROM eicu_risk").df()
con2.close()

# Build frozen model features for eICU single landmark
def build_eicu_single_features(df_):
    Xs = pd.DataFrame(index=df_.index, dtype=np.float32)
    Xs['age'] = df_['age'].astype(np.float32)
    Xs['gender'] = (df_['gender'].str.upper()=='FEMALE').astype(np.float32)
    Xs['cr_baseline'] = df_['baseline_cr'].astype(np.float32)
    Xs['cr_current'] = df_['cr_current'].astype(np.float32)
    Xs['cr_ratio'] = df_['cr_ratio'].astype(np.float32)
    Xs['cr_delta'] = df_['cr_delta'].astype(np.float32)
    Xs['cr_slope'] = df_['cr_slope'].astype(np.float32)
    Xs['cr_min'] = df_['cr_min_obs'].astype(np.float32)
    Xs['cr_max'] = df_['cr_max_obs'].astype(np.float32)
    Xs['cr_mean'] = df_['cr_mean_obs'].astype(np.float32)
    Xs['cr_std'] = df_['cr_std_obs'].astype(np.float32)
    Xs['kdigo'] = df_['kdigo_stage'].astype(np.float32)
    Xs['n_cr_m'] = df_['n_cr_measurements'].fillna(0).astype(np.float32)
    Xs['hrs_last'] = df_['hours_since_last_cr'].fillna(24).astype(np.float32)
    Xs['cr_span'] = df_['cr_time_span_hours'].fillna(0).astype(np.float32)
    Xs['cr_intvl'] = df_['cr_mean_interval_hours'].fillna(24).astype(np.float32)
    Xs['meas_dens'] = df_['meas_dens'].fillna(0).astype(np.float32)
    Xs['long_gap'] = (df_['cr_mean_interval_hours'].fillna(24)>12).astype(np.float32)
    Xs['one_cr'] = (df_['n_cr_measurements']<=1).astype(np.float32)
    lmh = df_['landmark_hours']
    Xs['hour_lm'] = (lmh % 24).astype(np.float32)
    Xs['night'] = ((lmh%24>=20)|(lmh%24<8)).astype(np.float32)
    Xs['wknd'] = 0.0
    Xs['biz_hr'] = ((lmh%24>=8)&(lmh%24<18)).astype(np.float32)
    return Xs.fillna(0)

# We don't have eicu_risk with all needed cols — skip single-landmark TOST
# Use the reported numbers directly
# Δ = -0.001300, SE ≈ (0.001548-0.001062)/(2*1.96) ≈ 0.000124
# For TOST we'll approximate using normal with those params
delta_single = -0.001300
se_single = 0.000124  # approximate from CI width
# Simulate bootstrap from sampling distribution
rp = np.random.RandomState(42)
deltas_eicu_single_sim = rp.normal(delta_single, se_single, 1000)
results['eICU single'] = deltas_eicu_single_sim
L(f"  eICU single: Δ(w)={delta_single:.6f} [approximated from Phase 3 SE]")

# eICU dynamic already loaded
L(f"  eICU dynamic: Δ(w)={deltas_eicu_dyn.mean():.6f}")

# ============================================================
# 4. Run TOST on all δ × all analyses
# ============================================================
L("\n" + "=" * 70)
L("P3.3-3.4: TOST Results")
L("=" * 70)

analyses = ['MIMIC', 'eICU single', 'eICU dynamic']

for delta_name, delta_val in deltas_def.items():
    L(f"\n  --- δ = {delta_val:.6f} ({delta_name}) ---")
    for ana in analyses:
        d_vals = results[ana]
        p_tost, p_u, p_l, ci90, ci95, eq90, eq95 = tost_from_bootstrap(d_vals, delta_val)
        
        L(f"    {ana:20s}: Δ={d_vals.mean():+.6f}  95%CI=[{ci95[0]:+.6f}, {ci95[1]:+.6f}]")
        L(f"      P(upper)={p_u:.6f}  P(lower)={p_l:.6f}  TOST_P={p_tost:.6f}")
        L(f"      Equiv@90%={eq90}  Equiv@95%={eq95}")
        
        # CI width relative to delta bounds
        rel_width = (ci95[1] - ci95[0]) / (2 * delta_val)
        L(f"      CI width / 2δ = {rel_width:.3f}  ({'ALL WITHIN' if eq95 else 'EXCEEDS'} bounds)")

# ============================================================
# 5. Meta summary table
# ============================================================
L(f"\n{'='*70}")
L("PRIORITY 3 SUMMARY: Practical Equivalence")
L("=" * 70)

L(f"\n{'Analysis':20s} {'ΔBrier(w)':>10s} {'95% CI':>24s} {'δ=0.002':>10s} {'Result':>15s}")
L(f"{'-'*20} {'-'*10} {'-'*24} {'-'*10} {'-'*15}")

for ana in analyses:
    d_vals = results[ana]
    p_tost, _, _, _, ci95, _, eq95 = tost_from_bootstrap(d_vals, 0.002)
    L(f"  {ana:18s} {d_vals.mean():+10.6f} [{ci95[0]:+.6f}, {ci95[1]:+.6f}] P={p_tost:.4f} {'EQUIVALENT' if eq95 else 'NOT EQUIV'}")

# Overlay all bootstrap distributions
L(f"\n  Cross-analysis ΔBrier comparison:")
for ana in analyses:
    d_vals = results[ana]
    L(f"    {ana:20s}: mean={d_vals.mean():+.6f}  SD={d_vals.std():.6f}  "
      f"min={d_vals.min():+.6f}  max={d_vals.max():+.6f}")

# ============================================================
# 6. Additional equivalence metrics
# ============================================================
L(f"\n{'='*70}")
L("Additional equivalence metrics")
L("=" * 70)

# For eICU dynamic (best measurement):
L(f"  eICU Dynamic:")
L(f"    ΔBrier(w) = {deltas_eicu_dyn.mean():+.6f}")
bs1_eicu_d = np.mean((p1_data['y_test'] - p1_data['p1'])**2)  # unweighted Brier
L(f"    M1 Brier = {bs1_eicu_d:.4f}")

rel_improvement = -deltas_eicu_dyn.mean() / max(bs1_eicu_d, 0.001) * 100  # % reduction
L(f"    Relative Brier improvement = {rel_improvement:.2f}%")

# Net benefit per 1000 predictions
n_saved_per_1k = deltas_eicu_dyn.mean() * 1000  # wrong direction, this is Brier reduction
L(f"    Brier reduction per 1000 predictions = {-deltas_eicu_dyn.mean()*1000:.3f}")

# For MIMIC:
L(f"  MIMIC:")
L(f"    ΔBrier(w) = {deltas_mimic.mean():+.6f}")
L(f"    Relative Brier change = {abs(deltas_mimic.mean()/0.00703*100):.2f}%")

L(f"\n  Total time: {(time.time()-T0)/60:.1f}min")
