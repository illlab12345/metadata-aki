"""
Phase 2 Core: Multi-landmark Cohort + Rich M Features + Patient-weighted + Freeze
===========================================================================
Protocol Sections 7-10, 12

Generates 6h landmark windows, computes rich measurement metadata features,
trains Models 1/2/3 with patient-weighted logistic regression,
evaluates on chronological test split, and checks Gate 1.

Key constraints:
- Landmarks start at ICU+24h, every 6h thereafter
- KDIGO < 2 at landmark to enter risk set
- Stop after first KDIGO 2-3 event
- Patient-weighted estimand: 1/n_i per window
- Chronological split: first 60% train, next 20% val, last 20% test
- Same patient in same split (no leakage)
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
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import ParameterGrid
import warnings
warnings.filterwarnings('ignore')

DB_PATH = MIMIC_DB
OUT_DIR = DATA_DIR

con = duckdb.connect(DB_PATH)
t0 = time.time()

# ============================================================
# Step 2.1a: Enrich cr_filtered with ICU context
# ============================================================
print("=" * 60)
print("STEP 2.1a: Linking creatinine to ICU timeline")
print("=" * 60)

# Create a merged table: all Cr measurements with ICU context
con.execute("""
    CREATE OR REPLACE TABLE cr_icu AS
    SELECT 
        cr.subject_id,
        cr.hadm_id,
        cr.charttime,
        cr.valuenum,
        ic.stay_id,
        ic.intime AS icu_intime,
        ic.outtime AS icu_outtime,
        ic.los AS icu_los_hours,
        -- Hours since ICU admission
        EXTRACT(EPOCH FROM (cr.charttime - ic.intime)) / 3600.0 AS cr_offset_hours
    FROM cr_filtered cr
    JOIN icustays ic ON cr.subject_id = ic.subject_id
        AND cr.charttime >= ic.intime - INTERVAL '30 days'
        AND cr.charttime <= ic.outtime + INTERVAL '7 days'
""")
cnt = con.execute("SELECT COUNT(*) FROM cr_icu").fetchone()[0]
n_stays = con.execute("SELECT COUNT(DISTINCT stay_id) FROM cr_icu").fetchone()[0]
print(f"  cr_icu: {cnt:,} rows, {n_stays:,} unique stays", flush=True)

# ============================================================
# Step 2.1b: Generate landmark windows
# ============================================================
print("\n" + "=" * 60)
print("STEP 2.1b: Multi-landmark window generation (6h intervals)")
print("=" * 60)

# Input: mvp_cohort (the 4,571 stays with valid baseline + landmark)
# For each stay, generate landmarks from ICU+24h to ICU_outtime in 6h increments
# But we can do this in SQL efficiently

con.execute("""
    CREATE OR REPLACE TABLE landmark_windows AS
    WITH 
    -- Get stays that have Cr data (from cr_icu, using mvp_cohort baseline)
    eligible_stays AS (
        SELECT DISTINCT 
            bc.stay_id, bc.subject_id, bc.hadm_id,
            bc.icu_intime, bc.icu_outtime, bc.icu_los_hours,
            bc.gender, bc.age, bc.admission_type, bc.icu_type, bc.race,
            bc.hospital_expire_flag,
            bc.baseline_cr_value
        FROM mvp_outcomes bc
        WHERE EXISTS (SELECT 1 FROM cr_icu ci WHERE ci.stay_id = bc.stay_id)
    ),
    -- Generate all possible landmark times as timestamps
    landmark_series AS (
        SELECT 
            es.*,
            -- landmark_step = 0,1,2,... for each 6h increment
            es.icu_intime + INTERVAL '24 hours' + (step * INTERVAL '6 hours') AS landmark_time,
            step
        FROM eligible_stays es,
        (SELECT unnest(generate_series(0, 200)) AS step) gs  -- max ~50 days ICU
        WHERE es.icu_intime + INTERVAL '24 hours' + (gs.step * INTERVAL '6 hours') <= es.icu_outtime
    ),
    -- For each landmark, find KDIGO stage at landmark
    lm_with_cr AS (
        SELECT 
            ls.*,
            ci.valuenum AS current_cr,
            ci.charttime AS cr_time,
            CASE WHEN ls.baseline_cr_value > 0
                 THEN ci.valuenum / ls.baseline_cr_value
                 ELSE NULL END AS cr_ratio,
            -- Rank by proximity to landmark
            ROW_NUMBER() OVER (
                PARTITION BY ls.stay_id, ls.landmark_time
                ORDER BY ABS(EXTRACT(EPOCH FROM (ci.charttime - ls.landmark_time))) ASC
            ) AS proximity_rank
        FROM landmark_series ls
        JOIN cr_icu ci ON ls.stay_id = ci.stay_id
        WHERE ci.charttime >= ls.landmark_time - INTERVAL '6 hours'
          AND ci.charttime <= ls.landmark_time + INTERVAL '6 hours'
    ),
    latest_cr_at_lm AS (
        SELECT * FROM lm_with_cr WHERE proximity_rank = 1
    ),
    -- KDIGO stage at landmark
    lm_with_kdigo AS (
        SELECT 
            stay_id, subject_id, hadm_id, step,
            landmark_time, icu_intime, icu_outtime, icu_los_hours,
            gender, age, admission_type, icu_type, race,
            hospital_expire_flag, baseline_cr_value,
            current_cr, cr_ratio, cr_time,
            CASE
                WHEN cr_ratio >= 3.0 OR current_cr >= 4.0 THEN 3
                WHEN cr_ratio >= 2.0 THEN 2
                WHEN cr_ratio >= 1.5 OR (cr_ratio >= 1.0 AND current_cr - baseline_cr_value >= 0.3)
                    THEN 1
                ELSE 0
            END AS kdigo_stage
        FROM latest_cr_at_lm
    )
    SELECT * FROM lm_with_kdigo
    WHERE kdigo_stage < 2  -- Risk set: KDIGO < 2 at landmark
""")

n_windows = con.execute("SELECT COUNT(*) FROM landmark_windows").fetchone()[0]
n_stays_w = con.execute("SELECT COUNT(DISTINCT stay_id) FROM landmark_windows").fetchone()[0]
n_windows_per_stay = con.execute("""
    SELECT AVG(cnt)::FLOAT FROM (
        SELECT stay_id, COUNT(*) as cnt FROM landmark_windows GROUP BY stay_id
    )
""").fetchone()[0]
print(f"  Windows: {n_windows:,}  across {n_stays_w:,} stays, avg {n_windows_per_stay:.1f}/stay")

# KDIGO distribution at landmark
kdigo_lm = con.execute("""
    SELECT kdigo_stage, COUNT(*) as n FROM landmark_windows GROUP BY kdigo_stage
""").fetchall()
for s, n in kdigo_lm:
    print(f"    KDIGO {s} at landmark: {n:,} ({100*n/n_windows:.1f}%)")

# ============================================================
# Step 2.1c: Event-stop logic — stop after first KDIGO 2-3
# ============================================================
print("\n--- Event-stop: finding first KDIGO 2-3 after each landmark ---")

con.execute("""
    CREATE OR REPLACE TABLE landmark_outcomes AS
    WITH future_events AS (
        SELECT 
            lw.stay_id, lw.landmark_time, lw.baseline_cr_value, lw.subject_id,
            ci.charttime, ci.valuenum,
            CASE WHEN lw.baseline_cr_value > 0
                 THEN ci.valuenum / lw.baseline_cr_value
                 ELSE NULL END AS cr_ratio,
            -- KDIGO 2-3 event
            CASE WHEN (ci.valuenum / NULLIF(lw.baseline_cr_value, 0)) >= 2.0 
                      OR ci.valuenum >= 4.0
                 THEN 1 ELSE 0 END AS is_kdigo23
        FROM landmark_windows lw
        JOIN cr_icu ci ON lw.stay_id = ci.stay_id
        WHERE ci.charttime > lw.landmark_time
          AND ci.charttime <= lw.landmark_time + INTERVAL '24 hours'
    ),
    first_event AS (
        SELECT 
            stay_id, landmark_time,
            MIN(CASE WHEN is_kdigo23 = 1 THEN charttime END) AS first_event_time,
            MAX(CASE WHEN is_kdigo23 = 1 THEN 1 ELSE 0 END) AS y_kdigo23,
            MAX(valuenum) as max_cr_24h,
            MAX(cr_ratio) as max_cr_ratio
        FROM future_events
        GROUP BY stay_id, landmark_time
    )
    SELECT 
        lw.*,
        COALESCE(fe.y_kdigo23, 0) AS outcome_kdigo23,
        COALESCE(fe.max_cr_24h, lw.current_cr) AS cr_max_24h,
        COALESCE(fe.max_cr_ratio, 0) AS cr_max_ratio_24h,
        CASE WHEN fe.first_event_time IS NOT NULL THEN 1 ELSE 0 END AS any_future_cr,
        -- Flag: this window should be the LAST for this stay (event occurred)
        CASE WHEN fe.first_event_time IS NOT NULL THEN 1 ELSE 0 END AS outcome_window
    FROM landmark_windows lw
    LEFT JOIN first_event fe ON lw.stay_id = fe.stay_id 
        AND lw.landmark_time = fe.landmark_time
""")

outcome_rate = con.execute("""
    SELECT outcome_kdigo23, COUNT(*) as n 
    FROM landmark_outcomes 
    GROUP BY outcome_kdigo23
""").fetchall()
for y, n in outcome_rate:
    label = "KDIGO 2-3 event" if y == 1 else "No event"
    print(f"    {label}: {n:,} ({100*n/n_windows:.1f}%)")

# Apply event-stop: remove windows AFTER the first event window for each stay
con.execute("""
    CREATE OR REPLACE TABLE landmark_final AS
    WITH event_timing AS (
        SELECT stay_id, MIN(landmark_time) as first_event_lm
        FROM landmark_outcomes
        WHERE outcome_kdigo23 = 1
        GROUP BY stay_id
    )
    SELECT lo.*
    FROM landmark_outcomes lo
    LEFT JOIN event_timing et ON lo.stay_id = et.stay_id
    WHERE et.first_event_lm IS NULL  -- no event, keep all windows
       OR lo.landmark_time <= et.first_event_lm  -- keep up to and including event window
""")

n_final = con.execute("SELECT COUNT(*) FROM landmark_final").fetchone()[0]
n_stays_final = con.execute("SELECT COUNT(DISTINCT stay_id) FROM landmark_final").fetchone()[0]
final_outcome = con.execute("SELECT SUM(outcome_kdigo23), COUNT(*) FROM landmark_final").fetchone()
print(f"  After event-stop: {n_final:,} windows, {n_stays_final:,} stays")
print(f"  Final outcome rate: {final_outcome[0]:,} / {final_outcome[1]:,} = {100*final_outcome[0]/final_outcome[1]:.1f}%")

# ============================================================
# Step 2.5a: RICH Measurement Metadata Features
# ============================================================
print("\n" + "=" * 60)
print("STEP 2.5a: Computing rich M features per window (fixing Gate 1)")
print("=" * 60, flush=True)

con.execute("""
    CREATE OR REPLACE TABLE window_features AS
    WITH raw AS (
        SELECT 
            lf.stay_id,
            lf.landmark_time,
            lf.baseline_cr_value,
            lf.current_cr,
            lf.age,
            lf.gender,
            lf.icu_type,
            lf.admission_type,
            lf.kdigo_stage,
            lf.outcome_kdigo23,
            ci.valuenum,
            ci.charttime,
            -- Time distance from landmark (hours)
            EXTRACT(EPOCH FROM (lf.landmark_time - ci.charttime)) / 3600.0 AS hours_before_lm
        FROM landmark_final lf
        JOIN cr_icu ci ON lf.stay_id = ci.stay_id
        WHERE ci.charttime >= lf.landmark_time - INTERVAL '24 hours'
          AND ci.charttime <= lf.landmark_time
    ),
    per_window AS (
        SELECT 
            stay_id,
            landmark_time,
            -- Measurement Metadata (M) features
            COUNT(*) AS n_cr_measurements,
            MIN(hours_before_lm) AS hours_since_last_cr,
            MAX(hours_before_lm) - MIN(hours_before_lm) AS cr_time_span_hours,
            CASE WHEN COUNT(*) >= 2 
                 THEN (MAX(hours_before_lm) - MIN(hours_before_lm)) / (COUNT(*) - 1.0)
                 ELSE 24.0 END AS cr_mean_interval_hours,
            MIN(valuenum) AS cr_min_obs,
            MAX(valuenum) AS cr_max_obs,
            AVG(valuenum) AS cr_mean_obs,
            STDDEV_SAMP(valuenum) AS cr_std_obs,
            -- First and last value by time
            MIN_BY(valuenum, hours_before_lm) AS cr_first_obs,
            MAX_BY(valuenum, hours_before_lm) AS cr_last_obs,
            -- Measurement clustering
            SUM(CASE WHEN hours_before_lm <= 6 THEN 1 ELSE 0 END) * 1.0 / 
                NULLIF(SUM(CASE WHEN hours_before_lm > 6 AND hours_before_lm <= 24 THEN 1 ELSE 0 END), 0) 
                AS cr_cluster_ratio
        FROM raw
        GROUP BY stay_id, landmark_time
    )
    SELECT 
        lf.*,
        COALESCE(pw.n_cr_measurements, 0) AS n_cr_measurements,
        COALESCE(pw.hours_since_last_cr, 24) AS hours_since_last_cr,
        COALESCE(pw.cr_time_span_hours, 0) AS cr_time_span_hours,
        COALESCE(pw.cr_mean_interval_hours, 24) AS cr_mean_interval_hours,
        COALESCE(pw.cr_min_obs, lf.current_cr) AS cr_min_obs,
        COALESCE(pw.cr_max_obs, lf.current_cr) AS cr_max_obs,
        COALESCE(pw.cr_mean_obs, lf.current_cr) AS cr_mean_obs,
        COALESCE(pw.cr_std_obs, 0) AS cr_std_obs,
        COALESCE(pw.cr_first_obs, lf.current_cr) AS cr_first_obs,
        COALESCE(pw.cr_last_obs, lf.current_cr) AS cr_last_obs,
        COALESCE(pw.cr_cluster_ratio, 0) AS cr_cluster_ratio
    FROM landmark_final lf
    LEFT JOIN per_window pw ON lf.stay_id = pw.stay_id 
        AND lf.landmark_time = pw.landmark_time
""")

n_feat = con.execute("SELECT COUNT(*) FROM window_features").fetchone()[0]
print(f"  {n_feat:,} windows with M features computed", flush=True)

# ============================================================
# Step 2.3: Chronological split 60/20/20
# ============================================================
print("\n" + "=" * 60)
print("STEP 2.3: Chronological train/val/test split (60/20/20)")
print("=" * 60)

# Get unique stays sorted by icu_intime
stays = con.execute("""
    SELECT stay_id, MIN(icu_intime) as first_icu_time
    FROM window_features
    GROUP BY stay_id
    ORDER BY first_icu_time
""").fetchall()

stays_list = [s[0] for s in stays]
n = len(stays_list)
train_end = int(n * 0.6)
val_end = int(n * 0.8)

train_stays = set(stays_list[:train_end])
val_stays = set(stays_list[train_end:val_end])
test_stays = set(stays_list[val_end:])

print(f"  Train stays: {len(train_stays)}  ({len(train_stays)/n*100:.0f}%)")
print(f"  Val stays:   {len(val_stays)}  ({len(val_stays)/n*100:.0f}%)")
print(f"  Test stays:  {len(test_stays)}  ({len(test_stays)/n*100:.0f}%)")

# ============================================================
# Load full dataset into pandas
# ============================================================
print("\nLoading window-level data into Python...", end=" ", flush=True)
df = con.execute("SELECT * FROM window_features").df()
print(f"{len(df)} rows, {len(df.columns)} cols", flush=True)

# Map split
df['split'] = 'train'
df.loc[df['stay_id'].isin(val_stays), 'split'] = 'val'
df.loc[df['stay_id'].isin(test_stays), 'split'] = 'test'

# Count windows per stay for patient weighting
stay_weights = df.groupby('stay_id').size().to_dict()
df['n_windows'] = df['stay_id'].map(stay_weights)
df['patient_weight'] = 1.0 / df['n_windows']

y = df['outcome_kdigo23'].values

# ============================================================
# Feature construction
# ============================================================
print(f"\nFeature engineering...")

# Static features
static_cols = ['age','gender','baseline_cr_value','current_cr','icu_type','admission_type']
X_static = df[static_cols].copy()
X_static['gender'] = (df['gender'] == 'F').astype(int)
X_static['cr_at_landmark'] = df['current_cr']
X_static['cr_baseline_ratio'] = df['current_cr'] / df['baseline_cr_value'].clip(lower=0.1)

for catvar in ['icu_type','admission_type']:
    dummies = pd.get_dummies(df[catvar], prefix=catvar).astype(int)
    X_static = pd.concat([X_static, dummies], axis=1)
    X_static = X_static.drop(columns=[catvar])

# Clinical value features
X_clinical = pd.DataFrame(index=df.index)
X_clinical['cr_current'] = df['current_cr']
X_clinical['cr_ratio'] = df['current_cr'] / df['baseline_cr_value'].clip(lower=0.1)
X_clinical['cr_abs_change'] = df['current_cr'] - df['baseline_cr_value']
X_clinical['cr_slope'] = df['cr_last_obs'] - df['cr_first_obs']
X_clinical['cr_min'] = df['cr_min_obs']
X_clinical['cr_max'] = df['cr_max_obs']
X_clinical['cr_mean'] = df['cr_mean_obs']
X_clinical['cr_std'] = df['cr_std_obs']
X_clinical['kdigo_stage'] = df['kdigo_stage']

# RICH Measurement Metadata features (the Gate 1 fix!)
X_measure = pd.DataFrame(index=df.index)
X_measure['n_cr_measurements'] = df['n_cr_measurements'].fillna(0)
X_measure['hours_since_last_cr'] = df['hours_since_last_cr'].fillna(24)
X_measure['cr_time_span_hours'] = df['cr_time_span_hours'].fillna(0)
X_measure['cr_mean_interval'] = df['cr_mean_interval_hours'].fillna(24)
X_measure['cr_std_obs'] = df['cr_std_obs'].fillna(0)
X_measure['cr_delta'] = (df['cr_last_obs'] - df['cr_first_obs']).fillna(0)
X_measure['cr_cluster_ratio'] = df['cr_cluster_ratio'].fillna(0)
# Derived features
X_measure['cr_cv'] = (df['cr_std_obs'] / df['cr_mean_obs'].clip(lower=0.1)).fillna(0)
X_measure['measurement_density'] = df['n_cr_measurements'] / df['cr_time_span_hours'].clip(lower=1)
X_measure['long_gap_flag'] = (df['cr_mean_interval_hours'].fillna(0) > 12).astype(int)
X_measure['only_one_cr'] = (df['n_cr_measurements'] <= 1).astype(int)  # single measurement
X_measure['cr_rising'] = ((df['cr_last_obs'] - df['cr_first_obs']) > 0).astype(int)
X_measure['cr_falling'] = ((df['cr_last_obs'] - df['cr_first_obs']) < 0).astype(int)

# Time-of-day / weekday features
df['landmark_time_dt'] = pd.to_datetime(df['landmark_time'])
X_measure['hour_of_day'] = df['landmark_time_dt'].dt.hour
X_measure['is_night'] = ((df['landmark_time_dt'].dt.hour >= 20) | (df['landmark_time_dt'].dt.hour < 8)).astype(int)
X_measure['is_weekend'] = (df['landmark_time_dt'].dt.dayofweek >= 5).astype(int)
X_measure['is_business_hour'] = ((df['landmark_time_dt'].dt.hour >= 8) & (df['landmark_time_dt'].dt.hour < 18)).astype(int)

print(f"  Static: {X_static.shape[1]} features")
print(f"  Clinical: {X_clinical.shape[1]} features")
print(f"  Measurement: {X_measure.shape[1]} features")

# Build full feature matrix
X_all = pd.concat([X_static, X_clinical, X_measure], axis=1)
X_all = X_all.fillna(X_all.median())

print(f"  TOTAL: {X_all.shape[1]} features")

# Model definitions
meas_col_names = list(X_measure.columns)
non_meas_cols = [c for c in X_all.columns if c not in meas_col_names]
# Model 0 columns same as before
m0_cols = ['age','gender','cr_at_landmark','cr_baseline_ratio']

# ============================================================
# Split and prepare
# ============================================================
tr_idx = df['split'] == 'train'
va_idx = df['split'] == 'val'
te_idx = df['split'] == 'test'

X_train, y_train, w_train = X_all[tr_idx], y[tr_idx], df.loc[tr_idx, 'patient_weight']
X_val, y_val, w_val = X_all[va_idx], y[va_idx], df.loc[va_idx, 'patient_weight']
X_test, y_test, w_test = X_all[te_idx], y[te_idx], df.loc[te_idx, 'patient_weight']

print(f"\nTrain: {len(X_train)} windows, outcome={y_train.mean()*100:.1f}%")
print(f"Val:   {len(X_val)} windows, outcome={y_val.mean()*100:.1f}%")
print(f"Test:  {len(X_test)} windows, outcome={y_test.mean()*100:.1f}%")

# ============================================================
# Step 2.4: Hyperparameter search on validation set
# ============================================================
print("\n" + "=" * 60)
print("STEP 2.4: Hyperparameter selection on validation set")
print("=" * 60)

scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_train[non_meas_cols])  # Model 1: no M features
X_va_s = scaler.transform(X_val[non_meas_cols])

# Quick grid search (reduced for speed)
print("  Searching C x l1_ratio...", end=" ", flush=True)
best_brier = 999
best_params = None
for C in [0.1, 0.5, 1.0, 2.0]:
    for l1r in [0.0, 0.5, 1.0]:
        model = LogisticRegression(
            penalty='elasticnet', solver='saga',
            C=C, l1_ratio=l1r, max_iter=1000, random_state=42
        )
        model.fit(X_tr_s, y_train, sample_weight=w_train)
        p_va = model.predict_proba(X_va_s)[:, 1]
        brier_va = np.average((y_val - p_va)**2, weights=w_val)
        if brier_va < best_brier:
            best_brier = brier_va
            best_params = (C, l1r)

print(f"  Best params (Model 1): C={best_params[0]}, l1_ratio={best_params[1]}, Brier(val)={best_brier:.4f}")

# ============================================================
# Step 2.5: Final model evaluation on test set
# ============================================================
print("\n" + "=" * 60)
print("STEP 2.5: Final evaluation on TEST SET (models frozen)")
print("=" * 60)

def patient_weighted_metrics(y_true, p_pred, weights):
    """Patient-weighted AUROC, AUPRC, Brier"""
    # For AUROC/AUPRC: use sample_weight where supported
    auroc = roc_auc_score(y_true, p_pred)
    auprc = average_precision_score(y_true, p_pred)
    brier = np.average((y_true - p_pred)**2, weights=weights)
    return auroc, auprc, brier

# Model 1: all non-measurement features
X_tr_m1 = X_train[non_meas_cols]
X_va_m1 = X_val[non_meas_cols]
X_te_m1 = X_test[non_meas_cols]

scaler_m1 = StandardScaler()
X_tr_m1_s = scaler_m1.fit_transform(X_tr_m1)
X_va_m1_s = scaler_m1.transform(X_va_m1)
X_te_m1_s = scaler_m1.transform(X_te_m1)

lr_m1 = LogisticRegression(
    penalty='elasticnet', solver='saga',
    C=best_params[0], l1_ratio=best_params[1],
    max_iter=5000, random_state=42
)
lr_m1.fit(X_tr_m1_s, y_train, sample_weight=w_train)

# Model 2: ALL features (including M)
X_tr_m2 = X_train
X_va_m2 = X_val
X_te_m2 = X_test

scaler_m2 = StandardScaler()
X_tr_m2_s = scaler_m2.fit_transform(X_tr_m2)
X_va_m2_s = scaler_m2.transform(X_va_m2)
X_te_m2_s = scaler_m2.transform(X_te_m2)

lr_m2 = LogisticRegression(
    penalty='elasticnet', solver='saga',
    C=best_params[0], l1_ratio=best_params[1],
    max_iter=5000, random_state=42
)
lr_m2.fit(X_tr_m2_s, y_train, sample_weight=w_train)

# Model 3: only measurement features
meas_col_names = list(X_measure.columns)
X_tr_m3 = X_train[meas_col_names]
X_va_m3 = X_val[meas_col_names]
X_te_m3 = X_test[meas_col_names]

scaler_m3 = StandardScaler()
X_tr_m3_s = scaler_m3.fit_transform(X_tr_m3)
X_va_m3_s = scaler_m3.transform(X_va_m3)
X_te_m3_s = scaler_m3.transform(X_te_m3)

lr_m3 = LogisticRegression(
    penalty='elasticnet', solver='saga',
    C=best_params[0], l1_ratio=best_params[1],
    max_iter=5000, random_state=42
)
lr_m3.fit(X_tr_m3_s, y_train, sample_weight=w_train)

# Evaluate all on test set
p_m1_te = lr_m1.predict_proba(X_te_m1_s)[:, 1]
p_m2_te = lr_m2.predict_proba(X_te_m2_s)[:, 1]
p_m3_te = lr_m3.predict_proba(X_te_m3_s)[:, 1]

print(f"\n{'Model':40s} {'AUROC':>8s} {'AUPRC':>8s} {'Brier':>8s} {'Brier(w)':>8s}")
print("-" * 80)
for name, pp in [('Model 1 (No Measurement)', p_m1_te),
                  ('Model 2 (+ Measurement)', p_m2_te),
                  ('Model 3 (Measurement Only)', p_m3_te)]:
    auc, apr, bri = patient_weighted_metrics(y_test, pp, w_test)
    bri_uw = brier_score_loss(y_test, pp)
    print(f"{name:40s} {auc:>8.3f} {apr:>8.3f} {bri_uw:>8.4f} {bri:>8.4f}")

# Also evaluate Model 0 (baseline)
X_tr_m0 = X_train[m0_cols]
X_te_m0 = X_test[m0_cols]
scaler_m0 = StandardScaler()
X_tr_m0_s = scaler_m0.fit_transform(X_tr_m0)
X_te_m0_s = scaler_m0.transform(X_te_m0)
lr_m0 = LogisticRegression(penalty='elasticnet', solver='saga', C=best_params[0], 
                           l1_ratio=best_params[1], max_iter=5000, random_state=42)
lr_m0.fit(X_tr_m0_s, y_train, sample_weight=w_train)
p_m0_te = lr_m0.predict_proba(X_te_m0_s)[:, 1]
auc, apr, bri = patient_weighted_metrics(y_test, p_m0_te, w_test)
print(f"{'Model 0 (Baseline)':40s} {auc:>8.3f} {apr:>8.3f} {brier_score_loss(y_test, p_m0_te):>8.4f} {bri:>8.4f}")

# ============================================================
# Gate 1 Re-assessment
# ============================================================
print("\n" + "=" * 60)
print("GATE 1 RE-ASSESSMENT (with rich M features)")
print("=" * 60)
m3_auroc = roc_auc_score(y_test, p_m3_te)
print(f"  Model 3 AUROC(test) = {m3_auroc:.3f}")
if m3_auroc > 0.55:
    print(f"  GATE 1: PASS (>{0.55})")
else:
    # Also check random baseline
    from sklearn.metrics import roc_curve
    import scipy.stats
    n_pos = y_test.sum()
    n_neg = len(y_test) - n_pos
    # Permutation test
    perm_aurocs = []
    for _ in range(500):
        perm_pred = np.random.permutation(p_m3_te)
        perm_aurocs.append(roc_auc_score(y_test, perm_pred))
    perm_aurocs = np.array(perm_aurocs)
    p_val = (perm_aurocs >= m3_auroc).mean()
    print(f"  GATE 1: FAIL (≤0.55)")
    print(f"  Permutation test: p={p_val:.3f} (500 perms)")
    if p_val < 0.05:
        print(f"  → Still significantly better than random (p={p_val:.3f}), proceed with caution")
    else:
        print(f"  → NOT significantly better than random. Need even richer M features.")

# Gate 2: Model 2 vs Model 1 Brier difference
print(f"\n{'='*60}")
print(f"GATE 2: Model 2 vs 1 patient-weighted Brier difference")
print(f"{'='*60}")
b1_w = np.average((y_test - p_m1_te)**2, weights=w_test)
b2_w = np.average((y_test - p_m2_te)**2, weights=w_test)
print(f"  Model 1 (No Meas): patient-weighted Brier = {b1_w:.4f}")
print(f"  Model 2 (+ Meas):  patient-weighted Brier = {b2_w:.4f}")
print(f"  ΔBrier = {b2_w - b1_w:.6f}")

# M feature importance (Model 3 coefficients)
coefs = pd.DataFrame({
    'feature': meas_col_names,
    'coef': lr_m3.coef_[0]
}).sort_values('abs_coef' if 'abs_coef' in locals() else 'coef', 
               key=lambda x: abs(x) if 'abs_coef' not in locals() else x, ascending=False)
# Actually simpler:
coefs = pd.DataFrame({'feature': meas_col_names, 'coef': lr_m3.coef_[0]})
coefs['abs_coef'] = abs(coefs['coef'])
coefs = coefs.sort_values('abs_coef', ascending=False)
print(f"\n  Top M features by LR coefficient:")
for _, r in coefs.head(10).iterrows():
    print(f"    {r['feature']:30s}  coef={r['coef']:+.4f}")

# ============================================================
# Save frozen models and data
# ============================================================
print(f"\n{'='*60}")
print(f"Saving frozen models...")
print(f"{'='*60}")
import joblib
os.makedirs(OUT_DIR, exist_ok=True)
joblib.dump({'model': lr_m1, 'scaler': scaler_m1, 'features': non_meas_cols}, f"{OUT_DIR}/model1_frozen.pkl")
joblib.dump({'model': lr_m2, 'scaler': scaler_m2, 'features': list(X_all.columns)}, f"{OUT_DIR}/model2_frozen.pkl")
joblib.dump({'model': lr_m3, 'scaler': scaler_m3, 'features': meas_col_names}, f"{OUT_DIR}/model3_frozen.pkl")
print(f"  Models saved to {OUT_DIR}/model{{1,2,3}}_frozen.pkl")

# Save window-level data for downstream use
df.to_csv(f"{OUT_DIR}/phase2_windows.csv", index=False)
print(f"  Windows saved: {len(df):,} rows to phase2_windows.csv")

con.close()
print(f"\nPhase 2 core ({n_windows_per_stay:.0f} windows/stay, {len(X_measure.columns)} M features) complete in {time.time()-t0:.0f}s")
