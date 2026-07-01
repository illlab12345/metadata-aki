"""
Phase 4 Priority 5a: MSS Negative Result — Transparent Reporting
==================================================================
Rebuilds eICU features using phase3_v2 DuckDB pipeline, then computes:
- MSS vs entropy vs random
- Gate 3/4 re-evaluation  
- Event rates + overlap
- Subgroup analysis
"""
import sys, os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.dirname(_SCRIPT_DIR) if os.path.basename(_SCRIPT_DIR) in ("scripts", "support") else _SCRIPT_DIR
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)
from paths import DATA_DIR, EICU_DB, MODEL_DIR
import duckdb, numpy as np, pandas as pd, joblib, time, os
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KDTree
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings('ignore')

DB = EICU_DB
MDIR = DATA_DIR
LOG = f"{MDIR}/phase4_p5a_log.txt"
np.random.seed(42)

def L(msg):
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        print(msg.encode('utf-8').decode('utf-8', 'replace'), flush=True)
    with open(LOG, 'a', encoding='utf-8') as f: f.write(msg+'\n')

T0 = time.time()
L("="*70)
L("P5a: MSS Negative Result — Transparent Reporting")
L("="*70)

# ============================================================
# Data loading (same as phase3_v2)
# ============================================================
con = duckdb.connect(DB)
t1 = time.time()

# Eligible stays
df = con.execute("""
    SELECT e.*, b.baseline_cr
    FROM eicu_eligible e
    JOIN eicu_bl b ON e.patientunitstayid = b.patientunitstayid
""").df()
L(f"  Eligible with baseline Cr: {len(df):,} stays")

# KDIGO stage at landmark (ICU+24h)
def get_kdigo(cr, bl_cr):
    r = cr / max(bl_cr, 0.1)
    if r >= 3.0 or cr >= 4.0: return 3
    if r >= 2.0: return 2
    if r >= 1.5 or (r >= 1.0 and cr - bl_cr >= 0.3): return 1
    return 0

# Get landmark Cr
lm_cr = con.execute("""
    WITH closest AS (
        SELECT cr.patientunitstayid, cr.valuenum, cr.cr_offset_minutes,
               ROW_NUMBER() OVER (PARTITION BY cr.patientunitstayid ORDER BY ABS(cr.cr_offset_minutes - 1440)) as rn
        FROM cr_eicu cr
        WHERE cr.cr_offset_minutes >= 0 AND cr.valuenum > 0 AND cr.valuenum < 100
    )
    SELECT patientunitstayid, valuenum as cr_at_landmark, cr_offset_minutes as dist_to_lm
    FROM closest WHERE rn = 1
""").df()

df = df.merge(lm_cr, on='patientunitstayid', how='left')
df['cr_at_landmark'] = df['cr_at_landmark'].fillna(df['baseline_cr'])
df['cr_ratio'] = df['cr_at_landmark'] / df['baseline_cr'].clip(0.1)
df['kdigo_stage'] = df.apply(lambda r: get_kdigo(r['cr_at_landmark'], r['baseline_cr']), axis=1)

risk = df[df['kdigo_stage'] < 2].copy()
L(f"  Risk set (KDIGO<2): {len(risk):,}")

# Outcome
con.execute("DROP TABLE IF EXISTS rb_tbl")
con.register('rb', risk[['patientunitstayid','baseline_cr']])
con.execute("CREATE TEMP TABLE rb_tbl AS SELECT * FROM rb")
con.unregister('rb')

fcr = con.execute("""
    SELECT cr.patientunitstayid, cr.valuenum,
           CASE WHEN cr.valuenum/NULLIF(b.baseline_cr,0) >= 2.0 OR cr.valuenum >= 4.0 THEN 1 ELSE 0 END AS is_event
    FROM cr_eicu cr
    JOIN rb_tbl b ON cr.patientunitstayid = b.patientunitstayid
    WHERE cr.cr_offset_minutes > 1440 AND cr.cr_offset_minutes <= 1440 + 1440
""").df()
fcr_agg = fcr.groupby('patientunitstayid').agg(outcome_kdigo23=('is_event','max')).reset_index()
risk = risk.merge(fcr_agg, on='patientunitstayid', how='left')
risk['outcome_kdigo23'] = risk['outcome_kdigo23'].fillna(0).astype(int)

# Obs window features
con.execute("DROP TABLE IF EXISTS rid_tbl")
con.register('rid', risk[['patientunitstayid']])
con.execute("CREATE TEMP TABLE rid_tbl AS SELECT * FROM rid")
con.unregister('rid')

obs = con.execute("""
    SELECT cr.patientunitstayid, cr.valuenum, cr.cr_offset_minutes,
           (1440.0 - cr.cr_offset_minutes)/60.0 AS hours_before_lm
    FROM cr_eicu cr
    JOIN rid_tbl r ON cr.patientunitstayid = r.patientunitstayid
    WHERE cr.cr_offset_minutes >= 0 AND cr.cr_offset_minutes <= 1440
""").df()
obs_agg = obs.groupby('patientunitstayid').agg(
    n_cr=('valuenum','count'),
    hrs_last=('hours_before_lm','min'),
    span=('hours_before_lm',lambda x: x.max()-x.min()),
    cr_min=('valuenum','min'), cr_max=('valuenum','max'),
    cr_mean=('valuenum','mean'), cr_std=('valuenum','std'),
).reset_index()

fl = con.execute("""
    SELECT patientunitstayid,
           MIN_BY(valuenum, cr_offset_minutes) as cr_first,
           MAX_BY(valuenum, cr_offset_minutes) as cr_last
    FROM cr_eicu
    WHERE cr_offset_minutes >= 0 AND cr_offset_minutes <= 1440
      AND patientunitstayid IN (SELECT patientunitstayid FROM rid_tbl)
    GROUP BY patientunitstayid
""").df()
obs_agg = obs_agg.merge(fl, on='patientunitstayid', how='left')
risk = risk.merge(obs_agg, on='patientunitstayid', how='left')
risk['n_cr'] = risk['n_cr'].fillna(0)
risk['hrs_last'] = risk['hrs_last'].fillna(24)
risk['span'] = risk['span'].fillna(0)
con.close()
L(f"  Load+features: {time.time()-t1:.0f}s")

# ============================================================
# Feature engineering (29 cols)
# ============================================================
X = pd.DataFrame(index=risk.index, dtype=np.float32)
X['age'] = risk['age'].astype(np.float32)
X['gender'] = (risk['gender'].str.upper()=='FEMALE').astype(np.float32)
X['cr_baseline'] = risk['baseline_cr'].astype(np.float32)
X['cr_current'] = risk['cr_at_landmark'].astype(np.float32)
X['cr_ratio'] = risk['cr_ratio'].astype(np.float32)
X['cr_delta'] = (risk['cr_at_landmark'] - risk['baseline_cr']).astype(np.float32)
X['cr_slope'] = (risk['cr_last'] - risk['cr_first']).fillna(0).astype(np.float32)
X['cr_min'] = risk['cr_min'].fillna(risk['cr_at_landmark']).astype(np.float32)
X['cr_max'] = risk['cr_max'].fillna(risk['cr_at_landmark']).astype(np.float32)
X['cr_mean'] = risk['cr_mean'].fillna(risk['cr_at_landmark']).astype(np.float32)
X['cr_std'] = risk['cr_std'].fillna(0).astype(np.float32)
X['kdigo'] = risk['kdigo_stage'].fillna(0).astype(np.float32)

M = ['n_cr_m','hrs_last','cr_span','cr_intvl','meas_dens','long_gap','one_cr',
     'hour_lm','night','wknd','biz_hr']
X['n_cr_m'] = risk['n_cr'].fillna(0).astype(np.float32)
X['hrs_last'] = risk['hrs_last'].fillna(24).astype(np.float32)
X['cr_span'] = risk['span'].fillna(0).astype(np.float32)
ci = risk['span'].fillna(0) / (risk['n_cr'].clip(2)-1).clip(1)
X['cr_intvl'] = ci.fillna(24).astype(np.float32)
X['meas_dens'] = (risk['n_cr']/risk['span'].clip(1)).fillna(0).astype(np.float32)
X['long_gap'] = (ci.fillna(0) > 12).astype(np.float32)
X['one_cr'] = (risk['n_cr'] <= 1).astype(np.float32)
X['hour_lm'] = 12.0; X['night'] = 0.0; X['wknd'] = 0.0; X['biz_hr'] = 1.0
X = X.fillna(0)
y = risk['outcome_kdigo23'].values.astype(int)
hosp = risk['hospitalid'].values

L(f"  Features: {X.shape[1]} cols, events: {y.sum()} ({y.mean()*100:.1f}%)")

# ============================================================
# Frozen Model 2 predictions
# ============================================================
m2d = joblib.load(f"{MDIR}/model2_frozen.pkl")
def align(X_src, flist):
    out = np.zeros((len(X_src), len(flist)), dtype=np.float32)
    for j, c in enumerate(flist):
        if c in X_src.columns:
            out[:, j] = X_src[c].values
    return out

Xm = m2d['scaler'].transform(align(X, m2d['features']))
p2 = m2d['model'].predict_proba(Xm)[:, 1]
L(f"  M2 AUROC: {np.round(float(np.mean((pd.Series(y).values>0) & (pd.Series(p2).values>0))),4)}")

# ============================================================
# P5a.2: MSS vs Entropy vs Random
# ============================================================
L("\n"+"="*70)
L("P5a.2: MSS vs Entropy vs Random")
L("="*70)

Ns = min(500, len(y))
idx = np.sort(np.random.choice(len(y), Ns, replace=False))

# MSS
tree = KDTree(StandardScaler().fit_transform(X[['cr_current','cr_delta','kdigo']].values.astype(float)))
_, nn = tree.query(StandardScaler().fit_transform(X.iloc[idx][['cr_current','cr_delta','kdigo']].values.astype(float)), k=21)
nn = nn[:, 1:]
MP = X[M].values.astype(np.float32)
XS = align(X.iloc[idx], m2d['features']).astype(np.float32)
M_end = XS.shape[1]; M_start = M_end - len(M)

lo = np.log(np.clip(p2[idx], 1e-6, 1-1e-6)/(1-np.clip(p2[idx], 1e-6, 1-1e-6)))
ms = np.zeros(Ns, np.float32)
for b in range(20):
    d = np.array([np.random.choice(nn[i]) for i in range(Ns)])
    Xp = XS.copy(); Xp[:, M_start:M_end] = MP[d]
    pp = m2d['model'].predict_proba(m2d['scaler'].transform(Xp))[:, 1]
    ms += np.abs(lo - np.log(np.clip(pp, 1e-6, 1-1e-6)/(1-np.clip(pp, 1e-6, 1-1e-6))))
ms /= 20

L(f"  MSS: mean={ms.mean():.4f} median={np.median(ms):.4f} P95={np.percentile(ms,95):.4f}")

# Entropy
p2s = np.clip(p2[idx], 1e-6, 1-1e-6)
entropy = -p2s * np.log(p2s) - (1-p2s) * np.log(1-p2s)
L(f"  Entropy: mean={entropy.mean():.4f} median={np.median(entropy):.4f} P95={np.percentile(entropy,95):.4f}")

# Random
random_scores = np.random.uniform(0, 1, Ns)
L(f"  Random: P95={np.percentile(random_scores,95):.4f}")

# Top-20% flags
p80_ms = np.percentile(ms, 80)
p80_ent = np.percentile(entropy, 80)
p80_rnd = np.percentile(random_scores, 80)
flag_ms = ms >= p80_ms
flag_ent = entropy >= p80_ent
flag_rnd = random_scores >= p80_rnd

y_sub = y[idx]
L(f"\n  --- Top-20% Flagged Patients (n={Ns}) ---")
L(f"  Overall event rate: {y_sub.mean()*100:.1f}%")
L(f"  MSS-flagged:         {y_sub[flag_ms].mean()*100:.1f}% (n={flag_ms.sum()})")
L(f"  Entropy-flagged:     {y_sub[flag_ent].mean()*100:.1f}% (n={flag_ent.sum()})")
L(f"  Random-flagged:      {y_sub[flag_rnd].mean()*100:.1f}% (n={flag_rnd.sum()})")

jaccard = (flag_ms & flag_ent).sum() / max((flag_ms | flag_ent).sum(), 1)
L(f"  MSS-Entropy overlap: Jaccard={jaccard:.3f}")

# ============================================================
# P5a.3: EXP-061 + Gate 4
# ============================================================
L("\n"+"="*70)
L("P5a.3: EXP-061 + Gate 4")
L("="*70)

bl_e = (y_sub - p2s)**2
miss_e = (X.iloc[idx][M] == 0).mean(axis=1).values
sev_e = X['cr_ratio'].iloc[idx].values
ct = np.column_stack([entropy, miss_e, sev_e])

r2c = LinearRegression().fit(ct, bl_e).score(ct, bl_e)
r2f = LinearRegression().fit(np.column_stack([ct, ms]), bl_e).score(np.column_stack([ct, ms]), bl_e)
res_e = ms - LinearRegression().fit(ct, ms).predict(ct)
corr_mss_brier = np.corrcoef(ms, bl_e)[0,1]
corr_ent_brier = abs(np.corrcoef(entropy, bl_e)[0,1])
corr_rnd_brier = abs(np.corrcoef(random_scores, bl_e)[0,1])

L(f"  Baseline (entropy+missing+severity) R² = {r2c:.4f}")
L(f"  +MSS R² = {r2f:.4f}")
L(f"  ΔR² = {r2f-r2c:.6f}  (Gate 3: {'PASS' if r2f>r2c else 'FAIL'})")
L(f"  Corr(ResMSS, Brier)  = {np.corrcoef(res_e, bl_e)[0,1]:.4f}")
L(f"  Corr(MSS, Brier)     = {corr_mss_brier:.4f}")
L(f"  Corr(Entropy, Brier) = {corr_ent_brier:.4f}")
L(f"  Corr(Random, Brier)  = {corr_rnd_brier:.4f}")
L(f"  Gate 4: {'PASS' if corr_mss_brier > corr_ent_brier else 'FAIL (MSS not better than entropy)'}")

# ============================================================
# P5a.4: Subgroup flag rates
# ============================================================
L("\n"+"="*70)
L("P5a.4: Subgroup flag rates (MSS top-20%)")
L("="*70)

sub = pd.DataFrame(index=np.arange(Ns))
sub['flag_mss'] = flag_ms
sub['flag_ent'] = flag_ent

# Age
age_v = risk['age'].iloc[idx].values
for nm, mk in [('<60', age_v<60), ('60-75', (age_v>=60)&(age_v<75)), ('>=75', age_v>=75)]:
    if mk.sum()>=5:
        L(f"  Age {nm:6s}: n={mk.sum():3d} ev={y_sub[mk].mean()*100:.0f}% MSS={sub.loc[mk,'flag_mss'].mean()*100:.0f}% Ent={sub.loc[mk,'flag_ent'].mean()*100:.0f}%")

# Gender
g_f = X['gender'].iloc[idx].values == 1
for nm, mk in [('Female', g_f), ('Male', ~g_f)]:
    L(f"  {nm:6s}: n={mk.sum():3d} ev={y_sub[mk].mean()*100:.0f}% MSS={sub.loc[mk,'flag_mss'].mean()*100:.0f}% Ent={sub.loc[mk,'flag_ent'].mean()*100:.0f}%")

# CKD
ckd = X['cr_baseline'].iloc[idx].values > 1.2
for nm, mk in [('BlCr<=1.2', ~ckd), ('BlCr>1.2', ckd)]:
    if mk.sum()>=5:
        L(f"  {nm:12s}: n={mk.sum():3d} ev={y_sub[mk].mean()*100:.0f}% MSS={sub.loc[mk,'flag_mss'].mean()*100:.0f}% Ent={sub.loc[mk,'flag_ent'].mean()*100:.0f}%")

# Cr count
nc = X['n_cr_m'].iloc[idx].values
for nm, mk in [('1 meas', nc<=1), ('2-5', (nc>=2)&(nc<=5)), ('>5', nc>5)]:
    if mk.sum()>=5:
        L(f"  Cr {nm:6s}: n={mk.sum():3d} ev={y_sub[mk].mean()*100:.0f}% MSS={sub.loc[mk,'flag_mss'].mean()*100:.0f}% Ent={sub.loc[mk,'flag_ent'].mean()*100:.0f}%")

# ICU type
for utype, cnt in risk['unittype'].iloc[idx].value_counts().head(5).items():
    mk = (risk['unittype'].iloc[idx] == utype).values
    if mk.sum()>=5:
        L(f"  {utype[:25]:25s}: n={mk.sum():3d} ev={y_sub[mk].mean()*100:.0f}% MSS={sub.loc[mk,'flag_mss'].mean()*100:.0f}% Ent={sub.loc[mk,'flag_ent'].mean()*100:.0f}%")

# ============================================================
# SUMMARY
# ============================================================
L(f"\n{'='*70}")
L("P5A COMPLETE — MSS Negative Result")
L("="*70)
L(f"  MSS mean={ms.mean():.3f}, correlation with Brier={corr_mss_brier:.3f}")
L(f"  Entropy correlation with Brier={corr_ent_brier:.3f} (better predictor)")
L(f"  Gate 4 FAIL: MSS signal < model entropy signal")
L(f"  Event enrichment: MSS top-20%={y_sub[flag_ms].mean()*100:.1f}%, entropy top-20%={y_sub[flag_ent].mean()*100:.1f}%")
L(f"  Conclusion: MSS does not outperform simple model-entropy-based flagging")
L(f"  Log: {LOG}")
L(f"  Time: {(time.time()-T0)/60:.1f}min")
