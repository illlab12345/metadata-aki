"""
Freeze MIMIC Models (Models 1, 2, 3) before Phase 3
"""
import sys, os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.dirname(_SCRIPT_DIR) if os.path.basename(_SCRIPT_DIR) in ("scripts", "support") else _SCRIPT_DIR
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)
from paths import DATA_DIR, MIMIC_DB, MODEL_DIR
import duckdb, pandas as pd, numpy as np, time, os
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, brier_score_loss
import joblib, warnings
warnings.filterwarnings('ignore')

DB_PATH = MIMIC_DB
OUT = DATA_DIR
os.makedirs(OUT, exist_ok=True)
np.random.seed(42)
t0 = time.time()

con = duckdb.connect(DB_PATH, read_only=True)
df = con.execute("SELECT * FROM window_features").df()
con.close()
print(f"Loaded {len(df)} windows", flush=True)

# Chronological split (60/20/20)
sl = sorted(df['stay_id'].unique(), key=lambda s: df[df['stay_id']==s]['icu_intime'].min())
n = len(sl)
tr_s = set(sl[:int(n*.6)]); va_s = set(sl[int(n*.6):int(n*.8)]); te_s = set(sl[int(n*.8):])
df['split'] = df['stay_id'].apply(lambda x: 'train' if x in tr_s else ('val' if x in va_s else 'test'))

# Patient weights
nw = df.groupby('stay_id').size().to_dict()
df['pw'] = 1.0 / df['stay_id'].map(nw)

# Features (29 columns — same as Phase 2 minimal)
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

# Pure measurement-process metadata (7 process + 4 calendar = 11)
# NOTE: cr_std_m, cr_delta_m, cr_clust, cr_cv, rising, falling REMOVED
#       — they are clinical Cr-value features, not measurement-process metadata.
#       cr_std is already in M1; cr_delta_m duplicates cr_slope.
M = ['n_cr_m','hrs_last','cr_span','cr_intvl','meas_dens','long_gap','one_cr',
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
tr_va = df['split'] != 'test'
te = df['split'] == 'test'

# Model 1: Non-measurement only
non_M_cols = [c for c in X.columns if c not in M]
print(f"\nModel 1: {len(non_M_cols)} non-M features", flush=True)
sc1 = StandardScaler()
m1 = LogisticRegression(penalty='l2',solver='lbfgs',C=0.5,max_iter=1000,random_state=42)
m1.fit(sc1.fit_transform(X[non_M_cols].values[tr_va]), y[tr_va])
p1 = m1.predict_proba(sc1.transform(X[non_M_cols].values[te]))[:,1]
auc1 = roc_auc_score(y[te], p1)
print(f"  M1 AUROC={auc1:.3f}", flush=True)

# Model 2: All features
print(f"\nModel 2: {X.shape[1]} features", flush=True)
sc2 = StandardScaler()
m2 = LogisticRegression(penalty='l2',solver='lbfgs',C=0.5,max_iter=1000,random_state=42)
m2.fit(sc2.fit_transform(X.values[tr_va]), y[tr_va])
p2 = m2.predict_proba(sc2.transform(X.values[te]))[:,1]
auc2 = roc_auc_score(y[te], p2)
print(f"  M2 AUROC={auc2:.3f}", flush=True)

# Model 3: Measurement only
print(f"\nModel 3: {len(M)} M features", flush=True)
sc3 = StandardScaler()
m3 = LogisticRegression(penalty='l2',solver='lbfgs',C=0.5,max_iter=1000,random_state=42)
m3.fit(sc3.fit_transform(X[M].values[tr_va]), y[tr_va])
p3 = m3.predict_proba(sc3.transform(X[M].values[te]))[:,1]
auc3 = roc_auc_score(y[te], p3)
print(f"  M3 AUROC={auc3:.3f}", flush=True)

# Save frozen models
joblib.dump({'model':m1, 'scaler':sc1, 'features':non_M_cols}, f"{OUT}/model1_frozen.pkl")
joblib.dump({'model':m2, 'scaler':sc2, 'features':list(X.columns)}, f"{OUT}/model2_frozen.pkl")
joblib.dump({'model':m3, 'scaler':sc3, 'features':M}, f"{OUT}/model3_frozen.pkl")
print(f"\nModels saved to {OUT}/model*_frozen.pkl", flush=True)
print(f"Time: {time.time()-t0:.0f}s")
