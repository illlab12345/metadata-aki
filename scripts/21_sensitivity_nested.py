"""
P0-3: Nested clinical baseline richness experiment
3 levels: Minimal(5) → Intermediate(8) → Rich(12)
Each level: M1(clinical only) vs M2(clinical + M)
Evaluated on MIMIC test, frozen for eICU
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
LOG_PATH = f"{MODEL_DIR}/phase4_p0_3_nested_log.txt"
T0 = time.time()

def log(msg):
    try: print(msg, flush=True)
    except: pass
    with open(LOG_PATH, 'a', encoding='utf-8') as f: f.write(msg + '\n')

log("=" * 70)
log("P0-3: Nested Clinical Baseline Experiment")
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
te = df['stay_id'].isin(te_s).values
tr_va = df['stay_id'].isin(tr_s | va_s).values

nw = df.groupby('stay_id').size().to_dict()
pw = 1.0 / df['stay_id'].map(nw).values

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

# ===================================================================
# 2. Define 3 clinical levels
# ===================================================================
levels = {
    'Minimal (5)':  ['age','gender','cr_baseline','cr_current','kdigo'],
    'Intermediate (8)': ['age','gender','cr_baseline','cr_current','cr_ratio','cr_delta','cr_slope','kdigo'],
    'Rich (12)': ['age','gender','cr_baseline','cr_current','cr_ratio','cr_delta','cr_slope',
                  'cr_min','cr_max','cr_mean','cr_std','kdigo'],
}

log(f"\n  Clinical richness levels:")
for name, cols in levels.items():
    log(f"    {name}: {cols}")

# ===================================================================
# 3. Train + evaluate for each level
# ===================================================================
results = []
model_store = {}

for level_name, clin_cols in levels.items():
    log(f"\n{'='*70}")
    log(f"  Level: {level_name} (clinical cols: {len(clin_cols)})")
    log(f"{'='*70}")

    # M1: clinical only
    Xc_tr = X.loc[tr_va, clin_cols].values
    Xc_te = X.loc[te, clin_cols].values
    sc1 = StandardScaler()
    m1 = LogisticRegression(penalty='l2', solver='lbfgs', C=0.5, max_iter=1000, random_state=42)
    m1.fit(sc1.fit_transform(Xc_tr), y[tr_va])
    p1 = m1.predict_proba(sc1.transform(Xc_te))[:,1]
    auc1 = roc_auc_score(y[te], p1, sample_weight=pw[te])
    bs1 = np.average((y[te]-p1)**2, weights=pw[te])
    log(f"  M1 ({len(clin_cols)} clin): AUROC={auc1:.4f} BS(w)={bs1:.6f}")

    # M2: clinical + metadata
    M2_cols = clin_cols + M_names
    X2_tr = X.loc[tr_va, M2_cols].values
    X2_te = X.loc[te, M2_cols].values
    sc2 = StandardScaler()
    m2 = LogisticRegression(penalty='l2', solver='lbfgs', C=0.5, max_iter=1000, random_state=42)
    m2.fit(sc2.fit_transform(X2_tr), y[tr_va])
    p2 = m2.predict_proba(sc2.transform(X2_te))[:,1]
    auc2 = roc_auc_score(y[te], p2, sample_weight=pw[te])
    bs2 = np.average((y[te]-p2)**2, weights=pw[te])
    delta = bs2 - bs1
    d_auc = auc2 - auc1
    log(f"  M2 (+11 M): AUROC={auc2:.4f} BS(w)={bs2:.6f}")
    log(f"  Delta: BS={delta:+.6f} AUROC={d_auc:+.4f}")

    # Bootstrap
    t_ids = df.loc[te, 'stay_id'].unique(); n_s = len(t_ids)
    BD = np.zeros(1000)
    for b in range(1000):
        bs_i = np.random.choice(t_ids, n_s, replace=True)
        bm = df.loc[te, 'stay_id'].isin(bs_i).values
        yb = y[te][bm]; p1b = p1[bm]; p2b = p2[bm]; wb = pw[te][bm]
        BD[b] = np.average((yb-p2b)**2, weights=wb) - np.average((yb-p1b)**2, weights=wb)
    ci_lo, ci_hi = np.percentile(BD, [2.5, 97.5])
    pv = 2 * min((BD<=0).mean(), (BD>=0).mean())
    log(f"  Bootstrap CI: [{ci_lo:+.6f}, {ci_hi:+.6f}] P={pv:.4f}")

    results.append({
        'level': level_name, 'n_clin': len(clin_cols),
        'auc1': auc1, 'bs1': bs1, 'auc2': auc2, 'bs2': bs2,
        'delta': delta, 'd_auc': d_auc, 'ci_lo': ci_lo, 'ci_hi': ci_hi,
        'pv': pv, 'colnames': clin_cols,
    })

    # Store frozen model
    model_store[f"nest_{level_name.split()[0]}_M1"] = {
        'model': m1, 'scaler': sc1, 'features': clin_cols, 'level': level_name}
    model_store[f"nest_{level_name.split()[0]}_M2"] = {
        'model': m2, 'scaler': sc2, 'features': M2_cols, 'level': level_name}

# ===================================================================
# 4. Summary table
# ===================================================================
log(f"\n{'='*70}")
log(f"4. SUMMARY: Metadata increment by clinical richness")
log(f"{'='*70}")

hdr = f"  {'Level':20s} {'Clin':>5s} {'AUC1':>7s} {'BS1':>10s} {'AUC2':>7s} {'BS2':>10s} {'Delta':>10s} {'95% CI':>24s} {'P':>6s}"
log(hdr)
log(f"  {'-'*105}")
for r in results:
    ci_str = f"[{r['ci_lo']:+.6f},{r['ci_hi']:+.6f}]"
    log(f"  {r['level']:20s} {r['n_clin']:>5} {r['auc1']:7.4f} {r['bs1']:10.6f} {r['auc2']:7.4f} {r['bs2']:10.6f} {r['delta']:+10.6f} {ci_str:>24s} {r['pv']:6.4f}")

log(f"\n  KEY FINDING:")
if all(abs(r['delta'])<0.002 for r in results):
    log(f"  Metadata increment is near-zero at ALL clinical richness levels.")
    log(f"  This rules out a ceiling effect — metadata does NOT provide")
    log(f"  incremental value even when clinical features are sparse.")
else:
    log(f"  Metadata increment varies by clinical richness.")
    deltas = [r['delta'] for r in results]
    if deltas[0] < min(deltas[1], deltas[2]):
        log(f"  Minimal clinical baseline shows larger metadata benefit.")
    else:
        log(f"  Pattern does not support ceiling effect hypothesis.")

# Save frozen models
log(f"\n  Saving frozen models...")
for k, v in model_store.items():
    joblib.dump(v, f"{MODEL_DIR}/nest_{k}_frozen.pkl")
log(f"  Saved {len(model_store)} models.")

log(f"\n  Total time: {(time.time()-T0)/60:.1f}min")
