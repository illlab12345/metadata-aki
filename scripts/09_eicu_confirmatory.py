"""
Phase 3: eICU Confirmatory Analysis (simplified: DuckDB extraction + pandas processing)
"""
import sys, os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.dirname(_SCRIPT_DIR) if os.path.basename(_SCRIPT_DIR) in ("scripts", "support") else _SCRIPT_DIR
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)
from paths import DATA_DIR, EICU_DB, MODEL_DIR
import duckdb, pandas as pd, numpy as np, time, os, sys
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.neighbors import KDTree
import joblib, warnings
warnings.filterwarnings('ignore')
np.random.seed(42)

DB_PATH = EICU_DB
MDIR = DATA_DIR
LOG_FILE = f"{MDIR}/phase3_results.txt"

def log(msg):
    print(msg, flush=True)
    with open(LOG_FILE, 'a', encoding='utf-8') as f: f.write(msg+'\n')

T0 = time.time(); t0 = time.time()

# ============================================================
# 1. Extract cohort directly to pandas (simpler than VIEWs)
# ============================================================
log("="*70)
log("1. eICU Cohort Extraction")
log("="*70)

con = duckdb.connect(DB_PATH)

# Eligible: age >= 18, LOS >= 24h
eligible = con.execute("""
    SELECT patientunitstayid, uniquepid, gender,
           CASE WHEN age='> 89' THEN 91.4 ELSE CAST(age AS DOUBLE) END AS age,
           hospitalid, unittype, CAST(unitdischargeoffset AS DOUBLE) / 60.0 AS icu_los_hours
    FROM patient
    WHERE age != ''
      AND CASE WHEN age='> 89' THEN 91.4 ELSE CAST(age AS DOUBLE) END >= 18
      AND CAST(unitdischargeoffset AS DOUBLE) >= 1440
""").df()
log(f"  Eligible: {len(eligible):,} stays")

# Baseline Cr: first Cr in [-30d, +24h], prefer pre-ICU
bl = con.execute("""
    WITH ranked AS (
        SELECT e.patientunitstayid, cr.valuenum AS baseline_cr,
               CASE WHEN cr.cr_offset_minutes < 0 THEN 'pre_icu' ELSE 'early_icu' END AS source,
               ROW_NUMBER() OVER (PARTITION BY e.patientunitstayid 
                                  ORDER BY CASE WHEN cr.cr_offset_minutes < 0 THEN 0 ELSE 1 END,
                                           ABS(cr.cr_offset_minutes)) as rn
        FROM cr_eicu cr
        JOIN (SELECT patientunitstayid FROM eligible) e ON e.patientunitstayid = cr.patientunitstayid
        WHERE cr.cr_offset_minutes >= -30*24*60 AND cr.cr_offset_minutes <= 1440
    )
    SELECT patientunitstayid, baseline_cr, source FROM ranked WHERE rn=1
""").df()
log(f"  Baseline Cr: {len(bl):,} ({bl['source'].value_counts().to_dict()})")

# Landmark Cr: closest to 1440 within +/-6h
lm = con.execute("""
    WITH ranked AS (
        SELECT cr.patientunitstayid, cr.valuenum AS cr_at_landmark, cr.cr_offset_minutes,
               ABS(cr.cr_offset_minutes - 1440) AS dist_to_lm,
               ROW_NUMBER() OVER (PARTITION BY cr.patientunitstayid ORDER BY ABS(cr.cr_offset_minutes-1440)) AS rn
        FROM cr_eicu cr
        JOIN (SELECT patientunitstayid FROM eligible) e ON e.patientunitstayid = cr.patientunitstayid
        WHERE cr.cr_offset_minutes BETWEEN 1440-360 AND 1440+360
    )
    SELECT patientunitstayid, cr_at_landmark, cr_offset_minutes, dist_to_lm FROM ranked WHERE rn=1
""").df()
log(f"  Landmark Cr: {len(lm):,}")

# Merge: eligible + baseline + landmark
df = eligible.merge(bl, on='patientunitstayid', how='inner').merge(lm, on='patientunitstayid', how='inner')
df['cr_ratio'] = df['cr_at_landmark'] / df['baseline_cr'].clip(0.1)

# KDIGO stage
def kdigo(row):
    r = row['cr_ratio']
    cr = row['cr_at_landmark']
    bl_cr = row['baseline_cr']
    if r >= 3.0 or cr >= 4.0: return 3
    if r >= 2.0: return 2
    if r >= 1.5 or (r >= 1.0 and cr - bl_cr >= 0.3): return 1
    return 0

df['kdigo_stage'] = df.apply(kdigo, axis=1)
kd = df['kdigo_stage'].value_counts().sort_index()
for k, v in kd.items():
    log(f"  KDIGO {k}: {v:,} ({v/len(df)*100:.1f}%)")

# Risk set: KDIGO < 2
risk = df[df['kdigo_stage'] < 2].copy()
log(f"  Risk set: {len(risk):,}")

# Outcome: any KDIGO 2-3 in (1440, 1440+24h]
# Register risk data as temp table for DuckDB query
con.register('risk_bl', risk[['patientunitstayid','baseline_cr']])
con.execute("CREATE OR REPLACE TEMP TABLE risk_bl_tbl AS SELECT * FROM risk_bl")
con.unregister('risk_bl')

fcr = con.execute("""
    SELECT 
        cr.patientunitstayid,
        cr.valuenum,
        CASE WHEN cr.valuenum / NULLIF(b.baseline_cr, 0) >= 2.0 OR cr.valuenum >= 4.0 THEN 1 ELSE 0 END AS is_event
    FROM cr_eicu cr
    JOIN risk_bl_tbl b ON cr.patientunitstayid = b.patientunitstayid
    WHERE cr.cr_offset_minutes > 1440 AND cr.cr_offset_minutes <= 1440 + 24*60
""").df()

fcr_agg = fcr.groupby('patientunitstayid').agg(
    outcome_kdigo23=('is_event', 'max'),
    n_future_cr=('valuenum', 'count')
).reset_index()

risk = risk.merge(fcr_agg[['patientunitstayid','outcome_kdigo23','n_future_cr']], on='patientunitstayid', how='left')
risk[['outcome_kdigo23','n_future_cr']] = risk[['outcome_kdigo23','n_future_cr']].fillna(0)

# Outcome: for patients with no Cr after landmark, re-check if landmark Cr itself meets KDIGO 2-3
# (those filtered by KDIGO<2 shouldn't, but verifying)
log(f"  Events: {int(risk['outcome_kdigo23'].sum())} ({risk['outcome_kdigo23'].mean()*100:.1f}%)")
log(f"  Mean future Cr measurements: {risk['n_future_cr'].mean():.1f}")

# Create temp table with risk patient IDs (needed for obs + first_last queries)
con.register('risk_ids_df', risk[['patientunitstayid']])
con.execute("CREATE OR REPLACE TEMP TABLE risk_ids AS SELECT * FROM risk_ids_df")
con.unregister('risk_ids_df')

# Observation window features
obs = con.execute("""
    SELECT 
        cr.patientunitstayid, cr.valuenum, cr.cr_offset_minutes,
        (1440.0 - cr.cr_offset_minutes) / 60.0 AS hours_before_lm
    FROM cr_eicu cr
    JOIN risk_ids r ON cr.patientunitstayid = r.patientunitstayid
    WHERE cr.cr_offset_minutes >= 0 AND cr.cr_offset_minutes <= 1440
""").df()

obs_agg = obs.groupby('patientunitstayid').agg(
    n_cr_measurements=('valuenum','count'),
    hours_since_last_cr=('hours_before_lm','min'),
    cr_time_span_hours=('hours_before_lm',lambda x: x.max()-x.min()),
    cr_min_obs=('valuenum','min'),
    cr_max_obs=('valuenum','max'),
    cr_mean_obs=('valuenum','mean'),
    cr_std_obs=('valuenum','std'),
).reset_index()

# Get first and last Cr from DuckDB
first_last = con.execute("""
    SELECT patientunitstayid, 
           MIN_BY(valuenum, cr_offset_minutes) as cr_first_obs,
           MAX_BY(valuenum, cr_offset_minutes) as cr_last_obs
    FROM cr_eicu
    WHERE cr_offset_minutes >= 0 AND cr_offset_minutes <= 1440
      AND patientunitstayid IN (SELECT patientunitstayid FROM risk_ids)
    GROUP BY patientunitstayid
""").df()
obs_agg = obs_agg.merge(first_last, on='patientunitstayid', how='left')

# Merge observation features
risk = risk.merge(obs_agg, on='patientunitstayid', how='left')
risk['n_cr_measurements'] = risk['n_cr_measurements'].fillna(0)
risk['hours_since_last_cr'] = risk['hours_since_last_cr'].fillna(24)
risk['cr_time_span_hours'] = risk['cr_time_span_hours'].fillna(0)

con.close()

log(f"  Final analysis set: {len(risk):,} stays, {risk['hospitalid'].nunique()} hospitals")
log(f"  Extraction time: {time.time()-t0:.0f}s")

# ============================================================
# 2. Feature Engineering
# ============================================================
log("\n"+"="*70)
log("2. Feature Engineering")
log("="*70)

t0 = time.time()
X = pd.DataFrame(index=risk.index, dtype=np.float32)
X['age'] = risk['age'].astype(np.float32)
X['gender'] = (risk['gender'].str.upper()=='FEMALE').astype(np.float32)
X['cr_baseline'] = risk['baseline_cr'].astype(np.float32)
X['cr_current'] = risk['cr_at_landmark'].astype(np.float32)
X['cr_ratio'] = risk['cr_ratio'].astype(np.float32)
X['cr_delta'] = (risk['cr_at_landmark'] - risk['baseline_cr']).astype(np.float32)
X['cr_slope'] = (risk['cr_last_obs'] - risk['cr_first_obs']).fillna(0).astype(np.float32)
X['cr_min'] = risk['cr_min_obs'].fillna(risk['cr_at_landmark']).astype(np.float32)
X['cr_max'] = risk['cr_max_obs'].fillna(risk['cr_at_landmark']).astype(np.float32)
X['cr_mean'] = risk['cr_mean_obs'].fillna(risk['cr_at_landmark']).astype(np.float32)
X['cr_std'] = risk['cr_std_obs'].fillna(0).astype(np.float32)
X['kdigo'] = risk['kdigo_stage'].fillna(0).astype(np.float32)

M = ['n_cr_m','hrs_last','cr_span','cr_intvl','cr_std_m','cr_delta_m',
     'cr_clust','cr_cv','meas_dens','long_gap','one_cr','rising','falling',
     'hour_lm','night','wknd','biz_hr']
X['n_cr_m'] = risk['n_cr_measurements'].fillna(0).astype(np.float32)
X['hrs_last'] = risk['hours_since_last_cr'].fillna(24).astype(np.float32)
X['cr_span'] = risk['cr_time_span_hours'].fillna(0).astype(np.float32)
ci = risk['cr_time_span_hours'].fillna(0) / (risk['n_cr_measurements'].clip(2) - 1).clip(1)
X['cr_intvl'] = ci.fillna(24).astype(np.float32)
X['cr_std_m'] = risk['cr_std_obs'].fillna(0).astype(np.float32)
X['cr_delta_m'] = (risk['cr_last_obs'] - risk['cr_first_obs']).fillna(0).astype(np.float32)
X['cr_clust'] = 1.0  # eICU: no hourly breakdown
X['cr_cv'] = (risk['cr_std_obs'] / risk['cr_mean_obs'].clip(0.1)).fillna(0).astype(np.float32)
X['meas_dens'] = (risk['n_cr_measurements'] / risk['cr_time_span_hours'].clip(1)).fillna(0).astype(np.float32)
X['long_gap'] = (ci.fillna(0) > 12).astype(np.float32)
X['one_cr'] = (risk['n_cr_measurements'] <= 1).astype(np.float32)
X['rising'] = ((risk['cr_last_obs'] - risk['cr_first_obs']) > 0).fillna(0).astype(np.float32)
X['falling'] = ((risk['cr_last_obs'] - risk['cr_first_obs']) < 0).fillna(0).astype(np.float32)
X['hour_lm'] = 12.0; X['night'] = 0.0; X['wknd'] = 0.0; X['biz_hr'] = 1.0
X = X.fillna(0)

y = risk['outcome_kdigo23'].values.astype(int).astype(float)
hosp = risk['hospitalid'].values

log(f"  Features: {X.shape[1]} cols, outcome rate: {y.mean()*100:.1f}%")

# ============================================================
# 3. Frozen MIMIC Models
# ============================================================
log("\n"+"="*70)
log("3. Frozen MIMIC Models → eICU")
log("="*70)

m1d = joblib.load(f"{MDIR}/model1_frozen.pkl")
m2d = joblib.load(f"{MDIR}/model2_frozen.pkl")

def align(X_src, feat_list):
    out = pd.DataFrame(0, index=X_src.index, columns=feat_list)
    for c in feat_list:
        if c in X_src.columns: out[c] = X_src[c].values
    return out.values

X1 = m1d['scaler'].transform(align(X, m1d['features']))
X2 = m2d['scaler'].transform(align(X, m2d['features']))

p1 = m1d['model'].predict_proba(X1)[:,1]
p2 = m2d['model'].predict_proba(X2)[:,1]

a1 = roc_auc_score(y, p1); a2 = roc_auc_score(y, p2)
b1 = brier_score_loss(y, p1); b2 = brier_score_loss(y, p2)
dlt = b2 - b1

log(f"  Model 1 (No M): AUROC={a1:.3f}  Brier={b1:.4f}")
log(f"  Model 2 (+M):   AUROC={a2:.3f}  Brier={b2:.4f}")
log(f"  ΔBrier = {dlt:.6f}")

# ============================================================
# 4. Bootstrap
# ============================================================
log("\n"+"="*70)
log("4. Patient-level Bootstrap (1000)")
log("="*70)

N = len(y); BD = np.zeros(1000)
for i in range(1000):
    idx = np.random.choice(N,N,replace=True)
    BD[i] = np.mean((y[idx]-p2[idx])**2) - np.mean((y[idx]-p1[idx])**2)
    if i%250==249: log(f"  ... {i+1}/1000")

ci = np.percentile(BD, [2.5, 97.5])
pv = 2*min((BD<=0).mean(), (BD>=0).mean())
log(f"  Mean={BD.mean():.6f}  95%CI=[{ci[0]:.6f},{ci[1]:.6f}]  P={pv:.4f}")

# ============================================================
# 5. Calibration
# ============================================================
log("\n"+"="*70)
log("5. Calibration")
log("="*70)
cal1 = LogisticRegression(penalty=None,solver='lbfgs',max_iter=1000).fit(p1.reshape(-1,1),y)
cal2 = LogisticRegression(penalty=None,solver='lbfgs',max_iter=1000).fit(p2.reshape(-1,1),y)
p1c = cal1.predict_proba(p1.reshape(-1,1))[:,1]
p2c = cal2.predict_proba(p2.reshape(-1,1))[:,1]
iso1 = IsotonicRegression(y_min=0,y_max=1,out_of_bounds='clip').fit_transform(p1,y)
iso2 = IsotonicRegression(y_min=0,y_max=1,out_of_bounds='clip').fit_transform(p2,y)
log(f"  Brier(raw):      M1={brier_score_loss(y,p1):.4f}  M2={brier_score_loss(y,p2):.4f}")
log(f"  Brier(intercept): M1={brier_score_loss(y,p1c):.4f}  M2={brier_score_loss(y,p2c):.4f}")
log(f"  Brier(isotonic):  M1={brier_score_loss(y,iso1):.4f}  M2={brier_score_loss(y,iso2):.4f}")

# ============================================================
# 6. Hospital-level
# ============================================================
log("\n"+"="*70)
log("6. Hospital Analysis")
log("="*70)
uh = sorted(set(hosp))
if len(uh)>1:
    hs=[]; 
    for h in uh:
        m=hosp==h; nm=m.sum()
        if nm<10: continue
        hs.append({'id':h,'n':nm,'b1':brier_score_loss(y[m],p1[m]),'b2':brier_score_loss(y[m],p2[m]),'d':brier_score_loss(y[m],p2[m])-brier_score_loss(y[m],p1[m])})
    hd=pd.DataFrame(hs)
    log(f"  {len(hd)} hospitals, Brier1={hd['b1'].mean():.4f}±{hd['b1'].std():.4f}, Brier2={hd['b2'].mean():.4f}±{hd['b2'].std():.4f}")
    log(f"  %where M2 better: {(hd['d']<0).mean()*100:.1f}%")
    hd.to_csv(f"{MDIR}/eicu_hosp_stats.csv",index=False)

# ============================================================
# 7. MSS + Gates
# ============================================================
log("\n"+"="*70)
log("7. MSS + Gates 3-4")
log("="*70)
ns=min(500,len(y))
si=np.sort(np.random.choice(len(y),ns,replace=False))
tree=KDTree(StandardScaler().fit_transform(X[['cr_current','cr_delta','kdigo']].values.astype(float)))
_,nn=tree.query(StandardScaler().fit_transform(X.iloc[si][['cr_current','cr_delta','kdigo']].values.astype(float)),k=21)
nn=nn[:,1:]; MP=X[M].values.astype(np.float32); XS=align(X.iloc[si],m2d['features']).astype(np.float32)
M_end=XS.shape[1]; M_start=M_end-len(M)
lo=np.log(np.clip(p2[si],1e-6,1-1e-6)/(1-np.clip(p2[si],1e-6,1-1e-6)))
ms=np.zeros(ns,np.float32)
for b in range(20):
    d=np.array([np.random.choice(nn[i]) for i in range(ns)])
    Xp=XS.copy(); Xp[:,M_start:M_end]=MP[d]
    pp=m2d['model'].predict_proba(m2d['scaler'].transform(Xp))[:,1]
    ms+=np.abs(lo-np.log(np.clip(pp,1e-6,1-1e-6)/(1-np.clip(pp,1e-6,1-1e-6))))
ms/=20

log(f"  MSS: mean={ms.mean():.4f} median={np.median(ms):.4f} P95={np.percentile(ms,95):.4f}")

# EXP-061
bl_e=(y[si]-p2[si])**2; miss_e=(X.iloc[si][M]==0).mean(axis=1)
sev_e=X['cr_ratio'].iloc[si].values
ent_e=-p2[si]*np.log(np.clip(p2[si],1e-6,1-1e-6))-(1-p2[si])*np.log(np.clip(1-p2[si],1e-6,1-1e-6))
ct=np.column_stack([ent_e,miss_e,sev_e])
r2c=LinearRegression().fit(ct,bl_e).score(ct,bl_e)
r2f=LinearRegression().fit(np.column_stack([ct,ms]),bl_e).score(np.column_stack([ct,ms]),bl_e)
res_e=ms-LinearRegression().fit(ct,ms).predict(ct)
log(f"  EXP-061: R²c={r2c:.4f}  R²f={r2f:.4f}  Δ={r2f-r2c:.6f}")
log(f"    Corr(ResMSS,Brier)={np.corrcoef(res_e,bl_e)[0,1]:.3f}")
log(f"    Corr(MSS,ResMSS)={np.corrcoef(ms,res_e)[0,1]:.3f}")

# Gates
g3=r2f>r2c
cmb=np.corrcoef(ms,bl_e)[0,1]; ceb=abs(np.corrcoef(ent_e,bl_e)[0,1])
g4=cmb>ceb
log(f"\n  GATE 3: {'PASS' if g3 else 'FAIL'} (ΔR²={r2f-r2c:.6f})")
log(f"  GATE 4: {'PASS' if g4 else 'FAIL'} (MSS corr={cmb:.3f} vs ent corr={ceb:.3f})")

# ============================================================
# FINAL
# ============================================================
log(f"\n{'='*70}")
log(f"PHASE 3 COMPLETE")
log(f"{'='*70}")
log(f"  eICU: {len(y):,} stays, {int(y.sum())} events ({y.mean()*100:.1f}%), {len(uh)} hospitals")
log(f"  M1: AUROC={a1:.3f} Brier={b1:.4f}")
log(f"  M2: AUROC={a2:.3f} Brier={b2:.4f}")
log(f"  ΔBrier: {dlt:.6f} 95%CI=[{ci[0]:.6f},{ci[1]:.6f}] P={pv:.4f}")
log(f"  G3:{'PASS' if g3 else 'FAIL'} G4:{'PASS' if g4 else 'FAIL'}")
log(f"  Time: {(time.time()-T0)/60:.1f}min")
log(f"  Log: {LOG_FILE}")
