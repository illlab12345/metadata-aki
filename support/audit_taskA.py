import sys, os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.dirname(_SCRIPT_DIR) if os.path.basename(_SCRIPT_DIR) in ("scripts", "support") else _SCRIPT_DIR
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)
from paths import DATA_DIR, MIMIC_DB, MODEL_DIR
"""Audit Task A r=1.000 — reviewer requirement #2"""
import duckdb, pandas as pd, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr, spearmanr

con = duckdb.connect(MIMIC_DB, read_only=True)
df = con.execute("SELECT * FROM window_features").df()
con.close()

sl = sorted(df['stay_id'].unique(), key=lambda s: df[df['stay_id']==s]['icu_intime'].min())
n_sl = len(sl)
tr_s = set(sl[:int(n_sl*.6)]); va_s = set(sl[int(n_sl*.6):int(n_sl*.8)])
te_s = set(sl[int(n_sl*.8):])
tr_va = df['stay_id'].isin(tr_s | va_s).values
is_te = df['stay_id'].isin(te_s).values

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

y_aki = df['outcome_kdigo23'].values
y_future_cr = df['any_future_cr'].values

Xc_tr = X.loc[tr_va].values; Xc_te = X.loc[is_te].values

sc_a = StandardScaler()
m_a = LogisticRegression(penalty='l2', solver='lbfgs', C=0.5, max_iter=1000, random_state=42)
m_a.fit(sc_a.fit_transform(Xc_tr), y_future_cr[tr_va])
p_a_te = m_a.predict_proba(sc_a.transform(Xc_te))[:,1]

sc1 = StandardScaler()
m1 = LogisticRegression(penalty='l2', solver='lbfgs', C=0.5, max_iter=1000, random_state=42)
m1.fit(sc1.fit_transform(Xc_tr), y_aki[tr_va])
p1_te = m1.predict_proba(sc1.transform(Xc_te))[:,1]

print("=== Task A r=1.000 AUDIT ===")
print(f"  Pearson r = {pearsonr(p_a_te, p1_te)[0]:.10f}")
print(f"  Spearman r = {spearmanr(p_a_te, p1_te)[0]:.10f}")
print(f"  Max |diff| = {np.max(np.abs(p_a_te - p1_te)):.10f}")
print(f"  Mean |diff| = {np.mean(np.abs(p_a_te - p1_te)):.10f}")
n_diff = np.sum(np.abs(p_a_te - p1_te) > 1e-10)
print(f"  N with |diff| > 1e-10 = {n_diff}/{len(p1_te)}")
print(f"  Same predictions? {np.array_equal(p_a_te, p1_te)}")

print()
print("=== Coefficient comparison ===")
feat_names = list(X.columns)
for i,fn in enumerate(feat_names):
    print(f"  {fn:15s}: TaskA_coef={m_a.coef_[0][i]:+10.6f}  M1_coef={m1.coef_[0][i]:+10.6f}")
ca = m_a.coef_[0]; cb = m1.coef_[0]
cos_sim = np.dot(ca,cb)/(np.linalg.norm(ca)*np.linalg.norm(cb))
print(f"  Cosine similarity = {cos_sim:.10f}")
print(f"  Angle (degrees) = {np.arccos(np.clip(cos_sim,-1,1))*180/np.pi:.4f}")

print()
print("=== Label correlation ===")
print(f"  P(AKI) = {y_aki[is_te].mean():.4f}")
print(f"  P(future Cr) = {y_future_cr[is_te].mean():.4f}")
print(f"  r(AKI, future Cr) = {pearsonr(y_aki[is_te].astype(float), y_future_cr[is_te].astype(float))[0]:.4f}")

print()
print("=== Sample predictions (first 20) ===")
for i in range(20):
    print(f"  win {i}: TaskA={p_a_te[i]:.10f}  M1={p1_te[i]:.10f}  diff={abs(p_a_te[i]-p1_te[i]):.2e}")

print()
print("=== Intercept ===")
print(f"  Task A intercept = {m_a.intercept_[0]:.6f}")
print(f"  M1 intercept = {m1.intercept_[0]:.6f}")
print(f"  Ratio = {m_a.intercept_[0]/m1.intercept_[0]:.4f}")
