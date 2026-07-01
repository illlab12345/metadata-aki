"""
Step 1.6-1.8 Combined: Feature Engineering + Modeling
Phase 1 MVP — Single landmark
"""
import sys, os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.dirname(_SCRIPT_DIR) if os.path.basename(_SCRIPT_DIR) in ("scripts", "support") else _SCRIPT_DIR
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)
from paths import MVP_COHORT_CSV, MVP_PRED_CSV
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
import lightgbm as lgb
import time, os

t0 = time.time()

# ============================================================
# 0. Load cohort
# ============================================================
print("Loading cohort...", end=" ", flush=True)
df = pd.read_csv(MVP_COHORT_CSV)
print(f"{len(df)} rows", flush=True)

# Ensure datetime
for c in ['icu_intime','landmark_time','obs_start','obs_end','pred_start','pred_end']:
    if c in df.columns:
        df[c] = pd.to_datetime(df[c])

y = df['outcome_kdigo23'].values
print(f"  Outcome rate: {y.sum()}/{len(y)} = {y.mean()*100:.1f}%", flush=True)

# ============================================================
# Feature groups per Protocol Section 12
# ============================================================

# --- Static features ---
print("\n--- Static Features ---")
static_cols = ['age','gender','icu_los_hours','icu_type','admission_type',
               'baseline_cr_value','cr_at_landmark']
X_static = df[static_cols].copy()
X_static['gender'] = (df['gender'] == 'F').astype(int)
# baseline ratio (cr_at_landmark / baseline_cr)
X_static['cr_ratio'] = df['cr_at_landmark'] / df['baseline_cr_value'].clip(lower=0.1)
# Dummies for categoricals
for catvar in ['icu_type','admission_type']:
    dummies = pd.get_dummies(df[catvar], prefix=catvar).astype(int)
    X_static = pd.concat([X_static, dummies], axis=1)
    X_static = X_static.drop(columns=[catvar])
print(f"  {X_static.shape[1]} static features", flush=True)

# --- Clinical value trends from creatinine history ---
print("--- Clinical Value Features (Cr trends) ---")
# For MVP, compute creatinine trend from observation window data
# observation window: [landmark-24h, landmark]
# We'll compute: recent Cr, Cr slope, Cr min/max/mean in obs window
# For simplicity in MVP, use the existing cohort data (cr_at_landmark = recent Cr)
X_clinical = pd.DataFrame(index=df.index)
X_clinical['cr_recent'] = df['cr_at_landmark'].values
X_clinical['cr_baseline_ratio'] = df['cr_at_landmark'] / df['baseline_cr_value'].clip(lower=0.1)
X_clinical['cr_abs_change'] = df['cr_at_landmark'] - df['baseline_cr_value']
X_clinical['cr_max_ratio'] = df['cr_max_ratio_24h'].values if 'cr_max_ratio_24h' in df.columns else X_clinical['cr_baseline_ratio']
print(f"  {X_clinical.shape[1]} clinical features", flush=True)

# --- Measurement metadata ---
print("--- Measurement Metadata ---")
# In MVP: based on having future creatinine measurement
X_measure = pd.DataFrame(index=df.index)
X_measure['has_future_cr'] = df['has_future_cr'].values
# Surrogate: measurement density (how many Cr in obs window)
# For MVP, we'll use a simple approximation
# Flag whether patient has any recent Cr (within 6h of landmark)
X_measure['cr_recent_6h'] = 1  # all have since they're at landmark
X_measure['measurement_count'] = 1  # placeholder — will be enhanced in Phase 2
print(f"  {X_measure.shape[1]} measurement features", flush=True)

# ============================================================
# Define Model feature sets per Protocol Section 13
# ============================================================
# Model 0: Clinical baseline (few variables)
X_m0_cols = ['age','gender','cr_at_landmark','cr_ratio']
# Ensure they exist in combined X
for c in X_m0_cols:
    if c not in df.columns and c not in X_static.columns and c not in X_clinical.columns:
        print(f"WARNING: {c} not found!")

# Build full feature matrix
X_all = pd.concat([
    X_static, X_clinical, X_measure
], axis=1)
X_all = X_all.fillna(X_all.median())

print(f"\nFull feature matrix: {X_all.shape[0]} rows × {X_all.shape[1]} cols", flush=True)

# Model 0: clinical baseline
X_m0 = X_all[['age','gender','cr_at_landmark','cr_ratio']].values

# Model 1: all clinical values + static, NO measurement metadata
meas_cols = [c for c in X_all.columns if c in X_measure.columns or 'measure' in c.lower() or 'future' in c.lower()]
all_but_meas = [c for c in X_all.columns if c not in meas_cols]
X_m1 = X_all[all_but_meas].values

# Model 2: Model 1 + measurement metadata
X_m2 = X_all.values

# Model 3: measurement-only
X_m3 = X_all[meas_cols].values

print(f"  Model 0: {X_m0.shape[1]} features", flush=True)
print(f"  Model 1: {X_m1.shape[1]} features", flush=True)
print(f"  Model 2: {X_m2.shape[1]} features", flush=True)
print(f"  Model 3: {X_m3.shape[1]} features", flush=True)

# ============================================================
# Train/Validation/Test split (60/20/20 by patient)
# ============================================================
print("\n--- Train/Validation/Test Split ---")
# Chronological split by icu_intime
df_sorted = df.sort_values('icu_intime')
n = len(df_sorted)
train_end = int(n * 0.6)
val_end = int(n * 0.8)

train_idx = df_sorted.index[:train_end]
val_idx = df_sorted.index[train_end:val_end]
test_idx = df_sorted.index[val_end:]

print(f"  Train: {len(train_idx)}  Val: {len(val_idx)}  Test: {len(test_idx)}")

y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]
print(f"  Train outcome rate: {y_train.mean()*100:.1f}%")
print(f"  Val outcome rate:   {y_val.mean()*100:.1f}%")
print(f"  Test outcome rate:  {y_test.mean()*100:.1f}%")

# ============================================================
# Step 1.7: Logistic Regression
# ============================================================
print("\n" + "="*60)
print("STEP 1.7: Logistic Regression (Elastic Net)")
print("="*60)

def fit_eval_logreg(X_tr, y_tr, X_va, y_va, X_te, y_te, name):
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)
    X_te_s = scaler.transform(X_te)
    
    # Elastic net with moderate regularization
    model = LogisticRegression(
        penalty='elasticnet', solver='saga',
        C=0.5, l1_ratio=0.5,
        max_iter=5000, random_state=42
    )
    model.fit(X_tr_s, y_tr)
    
    p_val = model.predict_proba(X_va_s)[:, 1]
    p_test = model.predict_proba(X_te_s)[:, 1]
    
    auroc_val = roc_auc_score(y_va, p_val)
    auroc_test = roc_auc_score(y_te, p_test)
    auprc_test = average_precision_score(y_te, p_test)
    brier_test = brier_score_loss(y_te, p_test)
    
    print(f"  {name:30s}: AUROC(val)={auroc_val:.3f}  AUROC(test)={auroc_test:.3f}  "
          f"AUPRC={auprc_test:.3f}  Brier={brier_test:.4f}")
    return {'name':name, 'auroc_val':auroc_val, 'auroc_test':auroc_test, 
            'auprc_test':auprc_test, 'brier_test':brier_test, 'probs':p_test, 'model':model}

lr_results = []
for X_tr, X_va, X_te, name in [
    (X_m0[train_idx], X_m0[val_idx], X_m0[test_idx], 'Model 0 (Baseline)'),
    (X_m1[train_idx], X_m1[val_idx], X_m1[test_idx], 'Model 1 (No Measurement)'),
    (X_m2[train_idx], X_m2[val_idx], X_m2[test_idx], 'Model 2 (+ Measurement)'),
    (X_m3[train_idx], X_m3[val_idx], X_m3[test_idx], 'Model 3 (Measurement Only)')]:
    res = fit_eval_logreg(X_tr, y_train, X_va, y_val, X_te, y_test, name)
    lr_results.append(res)

# ============================================================
# Step 1.8: LightGBM (sensitivity)
# ============================================================
print("\n" + "="*60)
print("STEP 1.8: LightGBM (Sensitivity)")
print("="*60)

def fit_eval_lgb(X_tr, y_tr, X_va, y_va, X_te, y_te, name):
    dtrain = lgb.Dataset(X_tr, label=y_tr)
    dval = lgb.Dataset(X_va, label=y_va, reference=dtrain)
    params = {
        'objective': 'binary', 'metric': 'auc',
        'boosting_type': 'gbdt', 'num_leaves': 31,
        'learning_rate': 0.05, 'feature_fraction': 0.8,
        'verbose': -1, 'random_state': 42
    }
    model = lgb.train(params, dtrain, num_boost_round=200,
                      valid_sets=[dval], callbacks=[lgb.early_stopping(20), lgb.log_evaluation(0)])
    p_val = model.predict(X_va)
    p_test = model.predict(X_te)
    auroc_val = roc_auc_score(y_va, p_val)
    auroc_test = roc_auc_score(y_te, p_test)
    auprc_test = average_precision_score(y_te, p_test)
    brier_test = brier_score_loss(y_te, p_test)
    print(f"  {name:30s}: AUROC(val)={auroc_val:.3f}  AUROC(test)={auroc_test:.3f}  "
          f"AUPRC={auprc_test:.3f}  Brier={brier_test:.4f}")
    return {'name':name, 'auroc_val':auroc_val, 'auroc_test':auroc_test, 
            'auprc_test':auprc_test, 'brier_test':brier_test, 'probs':p_test}

lgb_results = []
for X_tr, X_va, X_te, name in [
    (X_m1[train_idx], X_m1[val_idx], X_m1[test_idx], 'Model 1 LGB'),
    (X_m2[train_idx], X_m2[val_idx], X_m2[test_idx], 'Model 2 LGB'),
    (X_m3[train_idx], X_m3[val_idx], X_m3[test_idx], 'Model 3 LGB')]:
    res = fit_eval_lgb(X_tr, y_train, X_va, y_val, X_te, y_test, name)
    lgb_results.append(res)

# ============================================================
# Go/No-Go Assessment
# ============================================================
print("\n" + "="*60)
print("Go/No-Go ASSESSMENT")
print("="*60)

# Gate 1: Model 3 AUROC > 0.5 (significantly better than random)
m3_lr = [r for r in lr_results if 'Model 3' in r['name']][0]
gate1_pass = m3_lr['auroc_test'] > 0.55  # meaningful above random
print(f"\nGATE 1: Model 3 (Measurement-only) test AUROC = {m3_lr['auroc_test']:.3f}")
print(f"  {'PASS' if gate1_pass else 'FAIL'} (threshold >0.55)")

# Gate 2: Model 2 vs Model 1 Brier difference
m1_lr = [r for r in lr_results if 'Model 1' in r['name'] and 'No' in r['name']][0]
m2_lr = [r for r in lr_results if 'Model 2' in r['name'] and '+' in r['name']][0]
delta_brier = m2_lr['brier_test'] - m1_lr['brier_test']
print(f"\nGATE 2: Model 2 vs Model 1 Brier difference = {delta_brier:.4f}")
print(f"  Model 1 (No Meas): Brier={m1_lr['brier_test']:.4f}, AUROC={m1_lr['auroc_test']:.3f}")
print(f"  Model 2 (+ Meas):  Brier={m2_lr['brier_test']:.4f}, AUROC={m2_lr['auroc_test']:.3f}")
print(f"  {'Measurement metadata CHANGES performance' if abs(delta_brier)>0.001 else 'No meaningful difference'}")

# Summary table
print(f"\n{'='*70}")
print(f"{'Model':35s} {'AUROC(test)':>12s} {'AUPRC(test)':>12s} {'Brier(test)':>12s}")
print('-'*70)
for r in lr_results:
    print(f"{r['name']:35s} {r['auroc_test']:>12.3f} {r['auprc_test']:>12.3f} {r['brier_test']:>12.4f}")
print('-'*70)

print(f"\nTotal time: {time.time()-t0:.0f}s")

# Save predictions
results_df = pd.DataFrame({'y_true': y[test_idx], 'y_idx': test_idx})
for r in lr_results:
    results_df[r['name'].replace(' ','_')] = r['probs']
results_df.to_csv(MVP_PRED_CSV, index=False)
print("\nPredictions saved to mvp_predictions.csv")
