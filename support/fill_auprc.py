import sys, os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.dirname(_SCRIPT_DIR) if os.path.basename(_SCRIPT_DIR) in ("scripts", "support") else _SCRIPT_DIR
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)
from paths import DATA_DIR, MIMIC_DB, MODEL_DIR
"""Compute missing AUPRC values for results table."""
import duckdb, pandas as pd, numpy as np, joblib
from sklearn.metrics import average_precision_score

# ================================================================
# 1. MIMIC temporal — M3 AUPRC
# ================================================================
print("1. MIMIC temporal M3 AUPRC")
con = duckdb.connect(MIMIC_DB, read_only=True)
df = con.execute("SELECT * FROM window_features").df()
con.close()

sl = sorted(df['stay_id'].unique(), key=lambda s: df[df['stay_id']==s]['icu_intime'].min())
n = len(sl)
te_s = set(sl[int(n*0.8):])
mask = df['stay_id'].isin(te_s).values

# Build M3 features (11 metadata)
M = ['n_cr_m','hrs_last','cr_span','cr_intvl','meas_dens','long_gap','one_cr',
     'hour_lm','night','wknd','biz_hr']
Xm = pd.DataFrame(index=df.index, dtype=np.float32)
Xm['n_cr_m'] = df['n_cr_measurements'].fillna(0).astype(np.float32)
Xm['hrs_last'] = df['hours_since_last_cr'].fillna(24).astype(np.float32)
Xm['cr_span'] = df['cr_time_span_hours'].fillna(0).astype(np.float32)
Xm['cr_intvl'] = df['cr_mean_interval_hours'].fillna(24).astype(np.float32)
Xm['meas_dens'] = (df['n_cr_measurements']/df['cr_time_span_hours'].clip(1)).fillna(0).astype(np.float32)
Xm['long_gap'] = (df['cr_mean_interval_hours'].fillna(0)>12).astype(np.float32)
Xm['one_cr'] = (df['n_cr_measurements']<=1).astype(np.float32)
df['lm_dt'] = pd.to_datetime(df['landmark_time'])
Xm['hour_lm'] = df['lm_dt'].dt.hour.astype(np.float32)
Xm['night'] = ((df['lm_dt'].dt.hour>=20)|(df['lm_dt'].dt.hour<8)).astype(np.float32)
Xm['wknd'] = (df['lm_dt'].dt.dayofweek>=5).astype(np.float32)
Xm['biz_hr'] = ((df['lm_dt'].dt.hour>=8)&(df['lm_dt'].dt.hour<18)).astype(np.float32)
Xm = Xm.fillna(0)

y = df['outcome_kdigo23'].values

# Load frozen M3
bundle = joblib.load(r"d:\BaiduNetdiskDownload\JAMIA\project\data\model3_frozen.pkl")
m3 = bundle['model']; sc3 = bundle['scaler']
p3 = m3.predict_proba(sc3.transform(Xm.values[mask]))[:,1]
auprc_m3 = average_precision_score(y[mask], p3)
print(f"  M3 AUPRC (MIMIC test) = {auprc_m3:.4f}")
print(f"  y rate = {y[mask].mean():.4f}")

# ================================================================
# 2. eICU single-landmark — M1, M2, M3 AUPRC
# ================================================================
print("\n2. eICU single-landmark AUPRC")
con = duckdb.connect(EICU_DB, read_only=True)
edf = con.execute("SELECT * FROM eicu_risk").df()
con.close()
print(f"  eicu_risk rows: {len(edf)}")
print(f"  columns: {list(edf.columns)[:20]}...")

# Check what features are available
feat_cols = [c for c in edf.columns if any(k in c.lower() for k in 
    ['age','gender','cr_baseline','cr_current','cr_ratio','cr_delta','cr_slope',
     'cr_min','cr_max','cr_mean','cr_std','kdigo','n_cr','hrs','span','intvl',
     'dens','gap','hour_lm','night','wknd','biz','landmark','outcome'])]
print(f"  Relevant cols: {feat_cols}")
# Check for outcome
for c in edf.columns:
    if 'outcome' in c.lower() or 'kdigo' in c.lower() or 'aki' in c.lower() or 'event' in c.lower():
        print(f"  Outcome candidate: {c} = {edf[c].iloc[:5].values}")
