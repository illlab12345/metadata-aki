"""Quick compute eICU single AUPRC — SQL-only version."""
import duckdb, pandas as pd, numpy as np, joblib, time
from sklearn.metrics import average_precision_score, roc_auc_score

OUT = DATA_DIR
t0 = time.time()

con = duckdb.connect(EICU_DB, read_only=True)

# 1. Outcome: KDIGO>=2 in future 24h window
print("Computing outcome...", flush=True)
con.execute("""
import sys, os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.dirname(_SCRIPT_DIR) if os.path.basename(_SCRIPT_DIR) in ("scripts", "support") else _SCRIPT_DIR
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)
from paths import DATA_DIR, EICU_DB, MODEL_DIR
CREATE TEMP TABLE eicu_single_data AS
WITH risk_sel AS (
    SELECT patientunitstayid, gender, age, hospitalid, unittype, unitadmitsource,
           icu_los_minutes, icu_los_hours, baseline_cr, bl_source,
           cr_at_landmark, cr_offset_minutes, dist_to_lm, cr_ratio, rn, kdigo_stage
    FROM eicu_risk
),
future_aki AS (
    SELECT r.patientunitstayid,
           MAX(CASE WHEN c.valuenum / NULLIF(r.baseline_cr, 0) >= 2.0 OR c.valuenum >= 4.0 
               THEN 1 ELSE 0 END) as outcome_kdigo23
    FROM risk_sel r
    LEFT JOIN cr_eicu c ON r.patientunitstayid = c.patientunitstayid
        AND c.cr_offset_minutes > r.cr_offset_minutes
        AND c.cr_offset_minutes <= r.cr_offset_minutes + 1440
    GROUP BY r.patientunitstayid
),
obs_feat AS (
    SELECT r2.patientunitstayid,
        COUNT(c2.valuenum) as n_cr_m,
        COALESCE(MAX((r2.cr_offset_minutes - c2.cr_offset_minutes)/60.0), 24) as hrs_last,
        COALESCE((MAX(c2.cr_offset_minutes) - MIN(c2.cr_offset_minutes))/60.0, 0) as cr_span,
        CASE WHEN COUNT(*) > 1 
             THEN (MAX(c2.cr_offset_minutes) - MIN(c2.cr_offset_minutes))/60.0/(COUNT(*)-1) 
             ELSE 24 END as cr_intvl,
        COALESCE(MIN(c2.valuenum), 0) as cr_min_obs,
        COALESCE(MAX(c2.valuenum), 0) as cr_max_obs,
        COALESCE(AVG(c2.valuenum), 0) as cr_mean_obs,
        COALESCE(STDDEV(c2.valuenum), 0) as cr_std_obs,
        COALESCE(FIRST(c2.valuenum ORDER BY c2.cr_offset_minutes), 0) as cr_first_obs,
        COALESCE(LAST(c2.valuenum ORDER BY c2.cr_offset_minutes), 0) as cr_last_obs
    FROM risk_sel r2
    LEFT JOIN cr_eicu c2 ON r2.patientunitstayid = c2.patientunitstayid
        AND c2.cr_offset_minutes <= r2.cr_offset_minutes
        AND c2.cr_offset_minutes >= r2.cr_offset_minutes - 1440
    GROUP BY r2.patientunitstayid
)
SELECT r.*, 
       COALESCE(f.outcome_kdigo23, 0) as outcome_kdigo23,
       o.n_cr_m, o.hrs_last, o.cr_span, o.cr_intvl,
       o.cr_min_obs, o.cr_max_obs, o.cr_mean_obs, o.cr_std_obs,
       o.cr_first_obs, o.cr_last_obs
FROM risk_sel r
LEFT JOIN future_aki f ON r.patientunitstayid = f.patientunitstayid
LEFT JOIN obs_feat o ON r.patientunitstayid = o.patientunitstayid
""")
df = con.execute("SELECT * FROM eicu_single_data").df()
con.close()
print(f"Data: {len(df)} stays, events={df['outcome_kdigo23'].sum()}", flush=True)

# 2. Feature matrix
print("Building features...", flush=True)
X = pd.DataFrame(index=df.index, dtype=np.float32)
X['age'] = df['age'].fillna(60).astype(np.float32)
X['gender'] = (df['gender']=='Female').astype(np.float32)
X['cr_baseline'] = df['baseline_cr'].fillna(1.0).astype(np.float32)
X['cr_current'] = df['cr_at_landmark'].fillna(1.0).astype(np.float32)
X['cr_ratio'] = df['cr_ratio'].fillna(1.0).astype(np.float32)
X['cr_delta'] = (df['cr_at_landmark'] - df['baseline_cr']).fillna(0).astype(np.float32)
X['cr_slope'] = (df['cr_last_obs'] - df['cr_first_obs']).fillna(0).astype(np.float32)
X['cr_min'] = df['cr_min_obs'].fillna(0).astype(np.float32)
X['cr_max'] = df['cr_max_obs'].fillna(0).astype(np.float32)
X['cr_mean'] = df['cr_mean_obs'].fillna(0).astype(np.float32)
X['cr_std'] = df['cr_std_obs'].fillna(0).astype(np.float32)
X['kdigo'] = df['kdigo_stage'].fillna(0).astype(np.float32)
X['n_cr_m'] = df['n_cr_m'].fillna(0).astype(np.float32)
X['hrs_last'] = df['hrs_last'].fillna(24).astype(np.float32)
X['cr_span'] = df['cr_span'].fillna(0).astype(np.float32)
X['cr_intvl'] = df['cr_intvl'].fillna(24).astype(np.float32)
X['meas_dens'] = (df['n_cr_m'] / df['cr_span'].clip(1)).fillna(0).astype(np.float32)
X['long_gap'] = (df['cr_intvl'].fillna(0) > 12).astype(np.float32)
X['one_cr'] = (df['n_cr_m'] <= 1).astype(np.float32)
lm_hour = (df['cr_offset_minutes'] / 60.0) % 24
X['hour_lm'] = lm_hour.astype(np.float32)
X['night'] = ((lm_hour >= 20) | (lm_hour < 8)).astype(np.float32)
X['wknd'] = np.float32(0)
X['biz_hr'] = ((lm_hour >= 8) & (lm_hour < 18)).astype(np.float32)
X = X.fillna(0)
y = df['outcome_kdigo23'].values.astype(int)
print(f"Feature matrix: {X.shape}, outcome rate: {y.mean():.4f}", flush=True)

# 3. Frozen models
print("Loading models...", flush=True)
def load_m(path):
    return joblib.load(path)
m1 = load_m(f"{OUT}/model1_frozen.pkl")
m2 = load_m(f"{OUT}/model2_frozen.pkl")
m3 = load_m(f"{OUT}/model3_frozen.pkl")

def align_features(X_src, flist):
    arr = np.zeros((len(X_src), len(flist)), dtype=np.float32)
    for j, c in enumerate(flist):
        if c in X_src.columns:
            arr[:, j] = X_src[c].values
    return arr

print("Scoring...", flush=True)
X1a = m1['scaler'].transform(align_features(X, m1['features']))
X2a = m2['scaler'].transform(align_features(X, m2['features']))
X3a = m3['scaler'].transform(align_features(X, m3['features']))
p1 = m1['model'].predict_proba(X1a)[:, 1]
p2 = m2['model'].predict_proba(X2a)[:, 1]
p3 = m3['model'].predict_proba(X3a)[:, 1]

print(f"\n=== eICU single-landmark AUPRC ===", flush=True)
print(f"  M1: AUROC={roc_auc_score(y,p1):.4f}  AUPRC={average_precision_score(y,p1):.4f}", flush=True)
print(f"  M2: AUROC={roc_auc_score(y,p2):.4f}  AUPRC={average_precision_score(y,p2):.4f}", flush=True)
print(f"  M3: AUROC={roc_auc_score(y,p3):.4f}  AUPRC={average_precision_score(y,p3):.4f}", flush=True)
print(f"Time: {time.time()-t0:.0f}s", flush=True)
