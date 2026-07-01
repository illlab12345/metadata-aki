import sys, os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.dirname(_SCRIPT_DIR) if os.path.basename(_SCRIPT_DIR) in ("scripts", "support") else _SCRIPT_DIR
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)
from paths import DATA_DIR, EICU_DB, PHASE4_P1_RESULTS_NPZ, PHASE4_P4_HOSP_CSV
﻿﻿﻿﻿"""
Phase 4 Priority 4: Hospital Heterogeneity Analysis
=====================================================
- Per-hospital 螖Brier on eICU dynamic test (frozen MIMIC models)
- DerSimonian-Laird random-effects meta-analysis
- I虏 heterogeneity statistic
- Hospital characteristics 鈫?螖Brier correlation
"""
import duckdb, numpy as np, pandas as pd, time, os
from scipy.stats import spearmanr
import warnings
warnings.filterwarnings('ignore')

OUT_DIR = DATA_DIR
LOG = f"{OUT_DIR}/phase4_p4_log.txt"
np.random.seed(42)

def L(msg):
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        print(msg.encode('utf-8').decode('utf-8', 'replace'), flush=True)
    with open(LOG, 'a', encoding='utf-8') as f: f.write(msg+'\n')

T0 = time.time()

# ============================================================
# P4.1: Load predictions + hospital grouping
# ============================================================
L("="*70)
L("P4.1: Load eICU dynamic test predictions + per-hospital 螖Brier")
L("="*70)

d = np.load(f"{OUT_DIR}/phase4_p1_results.npz")
yt = d['y_test']
p1 = d['p1']
p2 = d['p2']
wt = d['w_test']
ht = d['hosp_test']

# Build per-hospital stats
hospital_ids = np.unique(ht)
L(f"  Total predictions: {len(yt):,}")
L(f"  Unique hospitals: {len(hospital_ids)}")

# Per-hospital metrics
h_stats = []
for hid in hospital_ids:
    hm = ht == hid
    n_win = hm.sum()
    if n_win < 20:  # minimum stability threshold
        continue
    
    yh = yt[hm]
    p1h = p1[hm]
    p2h = p2[hm]
    wh = wt[hm]
    
    bs1 = np.average((yh - p1h)**2, weights=wh)
    bs2 = np.average((yh - p2h)**2, weights=wh)
    delta = bs2 - bs1
    
    # Bootstrap per-hospital CI (within-hospital, 200 reps)
    n_s_h = len(yh)
    d_boot = np.zeros(200)
    for b in range(200):
        idx = np.random.choice(n_s_h, n_s_h, replace=True)
        bs1b = np.average((yh[idx] - p1h[idx])**2, weights=wh[idx])
        bs2b = np.average((yh[idx] - p2h[idx])**2, weights=wh[idx])
        d_boot[b] = bs2b - bs1b
    
    ci_lo, ci_hi = np.percentile(d_boot, [2.5, 97.5])
    se_h = d_boot.std()
    var_h = se_h ** 2
    
    h_stats.append({
        'hospitalid': int(hid),
        'n_windows': n_win,
        'bs1_w': bs1,
        'bs2_w': bs2,
        'delta': delta,
        'se': se_h,
        'var': var_h,
        'ci_lo': ci_lo,
        'ci_hi': ci_hi,
    })

hdf = pd.DataFrame(h_stats)
hdf = hdf.sort_values('delta')
n_hosp = len(hdf)
L(f"  Hospitals with >=20 windows: {n_hosp}")
L(f"  螖Brier range: [{hdf['delta'].min():+.6f}, {hdf['delta'].max():+.6f}]")

# ============================================================
# P4.2: Distribution summary
# ============================================================
L("\n" + "="*70)
L("P4.2: Distribution of per-hospital 螖Brier")
L("="*70)

delta_all = hdf['delta'].values
L(f"  Hospitals: {n_hosp}")
L(f"  Mean 螖Brier:     {delta_all.mean():+.6f}")
L(f"  Median 螖Brier:   {np.median(delta_all):+.6f}")
L(f"  Std:             {delta_all.std():.6f}")
L(f"  IQR:             [{np.percentile(delta_all,25):+.6f}, {np.percentile(delta_all,75):+.6f}]")
L(f"  Range:           [{delta_all.min():+.6f}, {delta_all.max():+.6f}]")
L(f"  Min hospital:    hospitalid={hdf.iloc[0]['hospitalid']} (螖={hdf.iloc[0]['delta']:+.6f})")
L(f"  Max hospital:    hospitalid={hdf.iloc[-1]['hospitalid']} (螖={hdf.iloc[-1]['delta']:+.6f})")

# Improvement vs deterioration
n_improved = (hdf['delta'] < 0).sum()
n_worsened = (hdf['delta'] > 0).sum()
L(f"  M2 BETTER than M1: {n_improved}/{n_hosp} ({n_improved/n_hosp*100:.1f}%)")
L(f"  M2 WORSE than M1:  {n_worsened}/{n_hosp} ({n_worsened/n_hosp*100:.1f}%)")

# By magnitude bins
bins = [-np.inf, -0.01, -0.005, -0.001, 0, 0.001, 0.005, 0.01, np.inf]
labels = ['<-0.01','-0.01~-0.005','-0.005~-0.001','-0.001~0',
          '0~0.001','0.001~0.005','0.005~0.01','>0.01']
hdf['bin'] = pd.cut(hdf['delta'], bins=bins, labels=labels)
L(f"\n  螖Brier distribution by bin:")
for lab in labels:
    cnt = (hdf['bin'] == lab).sum()
    bar = '鈻? * cnt
    L(f"    {lab:>16s}: {cnt:3d} {bar}")

# Mean hospital size
L(f"\n  Hospital size: mean={hdf['n_windows'].mean():.0f} windows, median={hdf['n_windows'].median():.0f}")

# ============================================================
# P4.3: Forest plot (text-based)
# ============================================================
L("\n" + "="*70)
L("P4.3: Forest plot (top/bottom 20 hospitals)")
L("="*70)

# Show bottom 10 and top 10
L(f"  {'HospID':>8s}  {'n_win':>6s}  {'螖Brier':>10s}  {'95% CI':>24s}")
L(f"  {'鈹€'*8}  {'鈹€'*6}  {'鈹€'*10}  {'鈹€'*24}")
for _, r in hdf.head(10).iterrows():
    L(f"  {r['hospitalid']:8d}  {r['n_windows']:6d}  {r['delta']:+10.6f}  [{r['ci_lo']:+.6f}, {r['ci_hi']:+.6f}]")
L(f"  {'鈥?:>8s}")
for _, r in hdf.tail(10).iterrows():
    L(f"  {r['hospitalid']:8d}  {r['n_windows']:6d}  {r['delta']:+10.6f}  [{r['ci_lo']:+.6f}, {r['ci_hi']:+.6f}]")

# ============================================================
# P4.4-4.5: DerSimonian-Laird + I虏
# ============================================================
L("\n" + "="*70)
L("P4.4-4.5: DerSimonian-Laird random-effects meta-analysis")
L("="*70)

deltas_h = hdf['delta'].values
vars_h = hdf['var'].values
n_h = n_hosp

# Fixed-effect weights
w_fe = 1.0 / vars_h
fe_mean = np.sum(w_fe * deltas_h) / np.sum(w_fe)

# Cochran's Q
Q = np.sum(w_fe * (deltas_h - fe_mean)**2)
df = n_h - 1

# DerSimonian-Laird 蟿虏
C = np.sum(w_fe) - np.sum(w_fe**2) / np.sum(w_fe)
tau2 = max(0, (Q - df) / C)

# Random-effects weights
w_re = 1.0 / (vars_h + tau2)
re_mean = np.sum(w_re * deltas_h) / np.sum(w_re)
re_se = np.sqrt(1.0 / np.sum(w_re))
re_ci_lo = re_mean - 1.96 * re_se
re_ci_hi = re_mean + 1.96 * re_se

# I虏
I2 = max(0, (Q - df) / Q) * 100

# H虏
H2 = Q / df if df > 0 else 1.0

L(f"  Fixed-effect mean:  {fe_mean:+.6f}")
L(f"  Random-effects mean: {re_mean:+.6f} (SE={re_se:.6f})")
L(f"  Random-effects 95%CI: [{re_ci_lo:+.6f}, {re_ci_hi:+.6f}]")
L(f"  tau2 (between-hospital variance): {tau2:.8f}")
L(f"  tau  (between-hospital SD):       {np.sqrt(tau2):.6f}")
L(f"  Cochran's Q: {Q:.2f} (df={df})")
L(f"  Q p-value:   {1 - np.exp(-Q/2):.6f} (chi虏 approximation)")
L(f"  I2:          {I2:.1f}%")
L(f"  H2:          {H2:.2f}")

# I虏 interpretation
if I2 < 30:
    i2_stage = "LOW 鈥?consistency negligible, overall conclusion reliable"
elif I2 < 60:
    i2_stage = "MODERATE 鈥?needs discussion"
else:
    i2_stage = "HIGH 鈥?narrative should emphasize heterogeneity, seek explanatory variables"

L(f"\n  I虏 = {I2:.1f}% 鈫?{i2_stage}")

# Leave-one-out influence
L(f"\n  Leave-one-out sensitivity (top 5 influential hospitals):")
inf = []
for i in range(n_h):
    mask = np.ones(n_h, dtype=bool)
    mask[i] = False
    w_loo = 1.0 / vars_h[mask]
    mean_loo = np.sum(w_loo * deltas_h[mask]) / np.sum(w_loo)
    inf.append((hdf.iloc[i]['hospitalid'], abs(mean_loo - fe_mean), mean_loo))
inf.sort(key=lambda x: x[1], reverse=True)
for hid, diff, m_val in inf[:5]:
    L(f"    hospitalid={hid}: remove 鈫?FE mean={m_val:+.6f} (螖={diff:+.6f})")

# ============================================================
# P4.6: Hospital characteristics 鈫?螖Brier
# ============================================================
L("\n" + "="*70)
L("P4.6: Hospital characteristics vs 螖Brier")
L("="*70)

# Query hospital characteristics from eICU DuckDB
con = duckdb.connect(EICU_DB, read_only=True)

# Register hospital list
con.register('hlist', hdf[['hospitalid']])
con.execute("DROP TABLE IF EXISTS hlist_tbl")
con.execute("CREATE TEMP TABLE hlist_tbl AS SELECT * FROM hlist")
con.unregister('hlist')

# Get hospital-level stats (use eicu_bl for baseline_cr)
h_char = con.execute("""
    WITH h_cr AS (
        SELECT e.hospitalid, 
               COUNT(*) as n_stays,
               AVG(e.n_cr) as avg_n_cr,
               AVG(e.event) as event_rate
        FROM (
            SELECT cr.patientunitstayid, 
                   p.hospitalid,
                   COUNT(*) as n_cr,
                   MAX(CASE WHEN (cr.valuenum / NULLIF(bl.baseline_cr, 0)) >= 2.0 
                             OR cr.valuenum >= 4.0 THEN 1 ELSE 0 END) as event
            FROM cr_eicu cr
            JOIN patient p ON cr.patientunitstayid = p.patientunitstayid
            JOIN eicu_bl bl ON cr.patientunitstayid = bl.patientunitstayid
            WHERE cr.cr_offset_minutes >= 0 
              AND cr.valuenum > 0 AND cr.valuenum < 100
              AND p.hospitalid IN (SELECT hospitalid FROM hlist_tbl)
            GROUP BY cr.patientunitstayid, p.hospitalid
        ) e
        GROUP BY e.hospitalid
    ),
    h_type AS (
        SELECT hospitalid,
               unittype,
               COUNT(*) as type_cnt
        FROM patient
        WHERE hospitalid IN (SELECT hospitalid FROM hlist_tbl)
        GROUP BY hospitalid, unittype
    ),
    h_dominant_type AS (
        SELECT hospitalid,
               FIRST(unittype ORDER BY type_cnt DESC) as dominant_icu_type
        FROM h_type
        GROUP BY hospitalid
    )
    SELECT hc.*, ht.dominant_icu_type
    FROM h_cr hc
    LEFT JOIN h_dominant_type ht ON hc.hospitalid = ht.hospitalid
""").df()

# Merge with 螖Brier
hdf_char = hdf.merge(h_char, on='hospitalid', how='left')
L(f"  Hospitals with characteristic data: {len(hdf_char)}")

# Correlations
L(f"\n  Spearman correlations with 螖Brier:")
for var, label in [
    ('n_stays', 'Number of stays'),
    ('avg_n_cr', 'Avg Cr measurements per stay'),
    ('event_rate', 'KDIGO event rate'),
    ('n_windows', 'Number of windows'),
]:
    if var in hdf_char.columns and hdf_char[var].notna().sum() >= 5:
        r, pv = spearmanr(hdf_char[var].dropna(), hdf_char.loc[hdf_char[var].notna(), 'delta'])
        sig = '*' if pv < 0.05 else ''
        L(f"    {label:30s}: r={r:+.3f}  P={pv:.4f} {sig}")

# By dominant ICU type
L(f"\n  螖Brier by dominant ICU type:")
for icu_type in hdf_char['dominant_icu_type'].dropna().unique():
    sub = hdf_char[hdf_char['dominant_icu_type'] == icu_type]
    if len(sub) >= 3:
        mu = sub['delta'].mean()
        med = sub['delta'].median()
        L(f"    {icu_type:20s}: n={len(sub):3d}  mean={mu:+.6f}  median={med:+.6f}")

con.close()

# ============================================================
# Save per-hospital data
# ============================================================
hdf.to_csv(f"{OUT_DIR}/phase4_p4_hospital_deltas.csv", index=False)
L(f"\n  Per-hospital results saved to phase4_p4_hospital_deltas.csv")

# ============================================================
# SUMMARY
# ============================================================
L(f"\n{'='*70}")
L(f"PRIORITY 4 COMPLETE 鈥?HOSPITAL HETEROGENEITY")
L(f"{'='*70}")
L(f"  Hospitals analyzed: {n_hosp}")
L(f"  Per-hospital 螖Brier: mean={delta_all.mean():+.6f}, median={np.median(delta_all):+.6f}")
L(f"  M2 better: {n_improved}/{n_hosp} ({n_improved/n_hosp*100:.1f}%)")
L(f"  M2 worse:  {n_worsened}/{n_hosp} ({n_worsened/n_hosp*100:.1f}%)")
L(f"  Meta-analysis RE: 螖={re_mean:+.6f} 95%CI=[{re_ci_lo:+.6f},{re_ci_hi:+.6f}]")
L(f"  I虏 = {I2:.1f}% 鈫?{i2_stage}")
L(f"  蟿 = {np.sqrt(tau2):.6f} (between-hospital SD)")
L(f"\n  Interpretation:")
if I2 < 30:
    L(f"    Overall 螖Brier鈮? conclusion is CONSISTENT across hospitals.")
    L(f"    Measurement metadata provides negligible gain for all hospitals.")
elif I2 < 60:
    L(f"    Moderate heterogeneity 鈥?some hospitals benefit more than others,")
    L(f"    but mean effect is still negligible.")
else:
    L(f"    Substantial heterogeneity 鈥?hospitals differ in whether M helps.")
    L(f"    Overall null is an average, not a universal finding.")
L(f"\n  Total time: {(time.time()-T0)/60:.1f}min")
L(f"  Log: {LOG}")

