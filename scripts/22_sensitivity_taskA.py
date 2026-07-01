"""
P0-4: Task A control — predict future Cr measurement, compare to AKI prediction
Uses clinical features to predict any_future_cr, evaluates against AKI outcome
"""
import sys, os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.dirname(_SCRIPT_DIR) if os.path.basename(_SCRIPT_DIR) in ("scripts", "support") else _SCRIPT_DIR
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)
from paths import DATA_DIR, MIMIC_DB, MODEL_DIR
import duckdb, pandas as pd, numpy as np, time, os, warnings
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import joblib
warnings.filterwarnings('ignore')

DB_PATH = MIMIC_DB
MODEL_DIR = DATA_DIR
LOG_PATH = f"{MODEL_DIR}/phase4_p0_4_taskA_log.txt"
T0 = time.time()

def log(msg):
    try: print(msg, flush=True)
    except: pass
    with open(LOG_PATH, 'a', encoding='utf-8') as f: f.write(msg + '\n')

log("=" * 70)
log("P0-4: Task A Control — Future Cr Measurement Prediction")
log("=" * 70)

# ===================================================================
# 1. Load MIMIC, build features
# ===================================================================
con = duckdb.connect(DB_PATH, read_only=True)
df = con.execute("SELECT * FROM window_features").df()
con.close()

sl = sorted(df['stay_id'].unique(), key=lambda s: df[df['stay_id']==s]['icu_intime'].min())
n_sl = len(sl)
tr_s = set(sl[:int(n_sl*.6)]); va_s = set(sl[int(n_sl*.6):int(n_sl*.8)])
te_s = set(sl[int(n_sl*.8):])
tr_va = df['stay_id'].isin(tr_s | va_s).values
is_te = df['stay_id'].isin(te_s).values

nw = df.groupby('stay_id').size().to_dict()
pw = 1.0 / df['stay_id'].map(nw).values

# 12 clinical features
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
X = X.fillna(0)

# Targets
y_aki = df['outcome_kdigo23'].values        # AKI outcome
y_future_cr = df['any_future_cr'].values     # Future Cr measurement exists

log(f"  Windows: {len(df):,}  Train: {tr_va.sum():,}  Test: {is_te.sum():,}")
log(f"  AKI rate: {y_aki.mean()*100:.2f}%  Future CR rate: {y_future_cr.mean()*100:.2f}%")

# ===================================================================
# 2. Train Task A model: predict any_future_cr from clinical features
# ===================================================================
log(f"\n{'='*70}")
log(f"2. Train Task A: clinical → predict any_future_cr")
log(f"{'='*70}")

Xc_tr = X.loc[tr_va].values; yc_tr = y_future_cr[tr_va]
Xc_te = X.loc[is_te].values; yc_te = y_future_cr[is_te]

sc_a = StandardScaler()
m_a = LogisticRegression(penalty='l2', solver='lbfgs', C=0.5, max_iter=1000, random_state=42)
m_a.fit(sc_a.fit_transform(Xc_tr), yc_tr)
p_a_te = m_a.predict_proba(sc_a.transform(Xc_te))[:,1]
auc_a = roc_auc_score(yc_te, p_a_te)
log(f"  Task A (predict future Cr): AUROC on test = {auc_a:.4f}")
log(f"  P(future Cr|train) = {p_a_te.mean():.4f}")

# ===================================================================
# 3. Evaluate Task A predictions against AKI outcome
# ===================================================================
log(f"\n{'='*70}")
log(f"3. Task A predictions → AKI outcome evaluation")
log(f"{'='*70}")

# 3a. Direct correlation
auc_af = roc_auc_score(y_aki[is_te], p_a_te, sample_weight=pw[is_te])
bs_af = np.average((y_aki[is_te]-p_a_te)**2, weights=pw[is_te])
log(f"  Task A (future Cr model) vs AKI: AUROC={auc_af:.4f} BS(w)={bs_af:.6f}")

# 3b. Calibrate Task A predictions to AKI outcome on training data
#     (same method as M1/M2 logistic regression)
sc_a2 = StandardScaler()
p_a_tr = m_a.predict_proba(sc_a.transform(Xc_tr))[:,1]
m_a2 = LogisticRegression(penalty='l2', solver='lbfgs', C=0.5, max_iter=1000, random_state=42)
Xcal_tr = p_a_tr.reshape(-1,1)
m_a2.fit(sc_a2.fit_transform(Xcal_tr), y_aki[tr_va])
p_a2_te = m_a2.predict_proba(sc_a2.transform(p_a_te.reshape(-1,1)))[:,1]
auc_a2 = roc_auc_score(y_aki[is_te], p_a2_te, sample_weight=pw[is_te])
bs_a2 = np.average((y_aki[is_te]-p_a2_te)**2, weights=pw[is_te])
log(f"  Task A (calibrated to AKI): AUROC={auc_a2:.4f} BS(w)={bs_a2:.6f}")

# ===================================================================
# 4. Compare with M1 and M2
# ===================================================================
log(f"\n{'='*70}")
log(f"4. Comparison: Task A vs M1 vs M2")
log(f"{'='*70}")

# Train M1, M2 as before
M_names = ['n_cr_m','hrs_last','cr_span','cr_intvl','meas_dens','long_gap','one_cr',
           'hour_lm','night','wknd','biz_hr']

# Add M features
XM = X.copy()
XM['n_cr_m'] = df['n_cr_measurements'].fillna(0).astype(np.float32)
XM['hrs_last'] = df['hours_since_last_cr'].fillna(24).astype(np.float32)
XM['cr_span'] = df['cr_time_span_hours'].fillna(0).astype(np.float32)
XM['cr_intvl'] = df['cr_mean_interval_hours'].fillna(24).astype(np.float32)
XM['meas_dens'] = (df['n_cr_measurements']/df['cr_time_span_hours'].clip(1)).fillna(0).astype(np.float32)
XM['long_gap'] = (df['cr_mean_interval_hours'].fillna(0)>12).astype(np.float32)
XM['one_cr'] = (df['n_cr_measurements']<=1).astype(np.float32)
df['lm_dt'] = pd.to_datetime(df['landmark_time'])
XM['hour_lm'] = df['lm_dt'].dt.hour.astype(np.float32)
XM['night'] = ((df['lm_dt'].dt.hour>=20)|(df['lm_dt'].dt.hour<8)).astype(np.float32)
XM['wknd'] = (df['lm_dt'].dt.dayofweek>=5).astype(np.float32)
XM['biz_hr'] = ((df['lm_dt'].dt.hour>=8)&(df['lm_dt'].dt.hour<18)).astype(np.float32)
XM = XM.fillna(0)

non_M_cols = [c for c in X.columns if c not in M_names]

# M1
sc1 = StandardScaler()
m1 = LogisticRegression(penalty='l2', solver='lbfgs', C=0.5, max_iter=1000, random_state=42)
m1.fit(sc1.fit_transform(XM.loc[tr_va, non_M_cols].values), y_aki[tr_va])
p1 = m1.predict_proba(sc1.transform(XM.loc[is_te, non_M_cols].values))[:,1]
auc1 = roc_auc_score(y_aki[is_te], p1, sample_weight=pw[is_te])
bs1 = np.average((y_aki[is_te]-p1)**2, weights=pw[is_te])

# M2
M2_cols = non_M_cols + M_names
sc2 = StandardScaler()
m2 = LogisticRegression(penalty='l2', solver='lbfgs', C=0.5, max_iter=1000, random_state=42)
m2.fit(sc2.fit_transform(XM.loc[tr_va, M2_cols].values), y_aki[tr_va])
p2 = m2.predict_proba(sc2.transform(XM.loc[is_te, M2_cols].values))[:,1]
auc2 = roc_auc_score(y_aki[is_te], p2, sample_weight=pw[is_te])
bs2 = np.average((y_aki[is_te]-p2)**2, weights=pw[is_te])

# M3: pure metadata
M3_cols = M_names
sc3 = StandardScaler()
m3 = LogisticRegression(penalty='l2', solver='lbfgs', C=0.5, max_iter=1000, random_state=42)
m3.fit(sc3.fit_transform(XM.loc[tr_va, M3_cols].values), y_aki[tr_va])
p3 = m3.predict_proba(sc3.transform(XM.loc[is_te, M3_cols].values))[:,1]
auc3 = roc_auc_score(y_aki[is_te], p3, sample_weight=pw[is_te])
bs3 = np.average((y_aki[is_te]-p3)**2, weights=pw[is_te])

log(f"  {'Model':30s} {'AUROC':>7s} {'BS(w)':>10s}")
log(f"  {'-'*50}")
log(f"  {'M1 (clinical)':30s} {auc1:7.4f} {bs1:10.6f}")
log(f"  {'M2 (clinical + M)':30s} {auc2:7.4f} {bs2:10.6f}")
log(f"  {'M3 (pure M)':30s} {auc3:7.4f} {bs3:10.6f}")
log(f"  {'Task A (future Cr model)':30s} {auc_af:7.4f} {bs_af:10.6f}")
log(f"  {'Task A (calibrated to AKI)':30s} {auc_a2:7.4f} {bs_a2:10.6f}")

# Delta comparisons
log(f"\n  Delta comparisons (patient-weighted Brier):")
log(f"  M2 - M1:               {bs2-bs1:+.6f}")
log(f"  Task A(cal) - M1:      {bs_a2-bs1:+.6f}")
log(f"  Task A(raw) - M1:      {bs_af-bs1:+.6f}")
log(f"  M3 - Null (0.0265):    {bs3-0.026468:+.6f}")
log(f"  Task A(cal) - M2:      {bs_a2-bs2:+.6f}")

# Correlation between Task A predictions and M1/M2
corr_a1 = np.corrcoef(p_a_te, p1)[0,1]
corr_a2 = np.corrcoef(p_a_te, p2)[0,1]
log(f"\n  Correlations of Task A with M1/M2 predictions:")
log(f"  r(Task A, M1) = {corr_a1:.4f}")
log(f"  r(Task A, M2) = {corr_a2:.4f}")

# Bootstrap for Task A(cal) vs M1
t_ids = df.loc[is_te, 'stay_id'].unique(); n_s = len(t_ids)
BD_ta = np.zeros(1000)
for b in range(1000):
    bs_i = np.random.choice(t_ids, n_s, replace=True)
    bm = df.loc[is_te, 'stay_id'].isin(bs_i).values
    yb = y_aki[is_te][bm]; pab = p_a2_te[bm]; p1b = p1[bm]; wb = pw[is_te][bm]
    BD_ta[b] = np.average((yb-pab)**2, weights=wb) - np.average((yb-p1b)**2, weights=wb)
ci_lo, ci_hi = np.percentile(BD_ta, [2.5, 97.5])
pv_ta = 2 * min((BD_ta<=0).mean(), (BD_ta>=0).mean())
log(f"\n  Task A(cal) - M1 bootstrap: mean={BD_ta.mean():+.6f} CI=[{ci_lo:+.6f},{ci_hi:+.6f}] P={pv_ta:.4f}")

# ===================================================================
# 5. Summary
# ===================================================================
log(f"\n{'='*70}")
log(f"5. INTERPRETATION")
log(f"{'='*70}")
log(f"  Task A (clinical→future Cr): AUROC={auc_a:.4f}")
log(f"  Task A vs AKI (raw):        AUROC={auc_af:.4f} BS={bs_af:.6f} (worse than M3)")
log(f"  Task A vs AKI (calibrated): AUROC={auc_a2:.4f} BS={bs_a2:.6f}")
log(f"  If metadata only captures measurement frequency, Task A would")
log(f"  perform similarly to M2 on AKI. Actual results: Task A AUROC is")
log(f"  {'higher' if auc_a2>auc2 else 'lower'} than M2 by {abs(auc_a2-auc2):.4f}.")

log(f"\n  Total time: {(time.time()-T0)/60:.1f}min")
