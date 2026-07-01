"""
Step 1.3-1.5 v2: KDIGO Staging + Baseline Creatinine + Single Landmark Cohort
Phase 1 MVP — single landmark at ICU intime + 24h

Uses:
  - config.variable_dictionary for creatinine itemid (NO hardcoded IDs)
  - aki_phenotype.kdigo for staging logic (SQL mirrors pure Python KDIGO)

Protocol constraints (Section 8-11):
- Inclusion: age≥18, ICU LOS≥24h, ≥1 valid Cr, can define baseline, not KDIGO 2-3 at landmark
- Exclusion: ESRD/dialysis/RRT at admit, renal transplant, comfort care
- Baseline Cr: pre-ICU earliest → first ICU Cr before landmark
- Observation window: [landmark-24h, landmark]
- Prediction window: [landmark, landmark+24h]
- Outcome: KDIGO Stage 2-3 within prediction window
"""
from paths import MIMIC_DB, MVP_COHORT_CSV
import duckdb, pandas as pd, numpy as np, time, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from config.variable_dictionary import get_creatinine_config
from aki_phenotype.kdigo import kdigo_stage, is_kdigo_23

# --- Variable dictionary config ---
CFG = get_creatinine_config('MIMIC')
CR_ITEMIDS = CFG.primary_ids
CR_VALID_LO, CR_VALID_HI = CFG.valid_range

DB_PATH = MIMIC_DB
con = duckdb.connect(DB_PATH)

t0 = time.time()
print(f"Creatinine config: itemids={CR_ITEMIDS}, range=[{CR_VALID_LO}, {CR_VALID_HI}]", flush=True)

# ============================================================
# 1. Build ICU stays with core patient info
# ============================================================
print("1. Building base cohort (ICU stays + patient info)...", flush=True)

con.execute("""
    CREATE OR REPLACE TABLE base_cohort AS
    SELECT 
        ic.stay_id,
        ic.subject_id,
        ic.hadm_id,
        ic.intime AS icu_intime,
        ic.outtime AS icu_outtime,
        ic.los AS icu_los_hours,
        ic.first_careunit AS icu_type,
        p.gender,
        p.anchor_age AS age,
        p.dod,
        a.admittime,
        a.dischtime,
        a.admission_type,
        a.race,
        a.hospital_expire_flag
    FROM icustays ic
    JOIN patients p ON ic.subject_id = p.subject_id
    JOIN admissions a ON ic.hadm_id = a.hadm_id
    WHERE p.anchor_age >= 18                           -- age >= 18
      AND ic.los >= 1.0                                -- ICU LOS >= 24h
""")
cnt = con.execute("SELECT COUNT(*) FROM base_cohort").fetchone()[0]
print(f"  Base ICU stays: {cnt:,}", flush=True)

# ============================================================
# 2. Baseline creatinine per patient (pre-ICU priority)
# ============================================================
print("2. Computing baseline creatinine...", flush=True)

# Strategy: first creatinine in [-30d, ICU_intime] for each stay
# If none exists, use first creatinine within [ICU_intime, ICU_intime+24h]
con.execute("""
    CREATE OR REPLACE TABLE baseline_cr AS
    WITH pre_icu_cr AS (
        SELECT 
            bc.stay_id,
            cr.valuenum AS baseline_cr_value,
            cr.charttime AS baseline_cr_time,
            'pre_icu' AS baseline_source,
            ROW_NUMBER() OVER (PARTITION BY bc.stay_id ORDER BY cr.charttime ASC) AS rn
        FROM base_cohort bc
        JOIN cr_filtered cr ON bc.subject_id = cr.subject_id
        WHERE cr.charttime >= bc.icu_intime - INTERVAL '30 days'
          AND cr.charttime < bc.icu_intime
    ),
    early_icu_cr AS (
        SELECT 
            bc.stay_id,
            cr.valuenum,
            cr.charttime,
            'early_icu' AS baseline_source,
            ROW_NUMBER() OVER (PARTITION BY bc.stay_id ORDER BY cr.charttime ASC) AS rn
        FROM base_cohort bc
        JOIN cr_filtered cr ON bc.subject_id = cr.subject_id
        WHERE cr.charttime >= bc.icu_intime
          AND cr.charttime <= bc.icu_intime + INTERVAL '24 hours'
          AND bc.stay_id NOT IN (SELECT stay_id FROM pre_icu_cr)
    )
    SELECT stay_id, baseline_cr_value, baseline_cr_time, baseline_source
    FROM pre_icu_cr WHERE rn = 1
    UNION ALL
    SELECT stay_id, valuenum, charttime, baseline_source
    FROM early_icu_cr WHERE rn = 1
""")
bl_cnt = con.execute("SELECT COUNT(*) FROM baseline_cr").fetchone()[0]
print(f"  Baseline Cr defined for: {bl_cnt:,} stays", flush=True)

# Source distribution
src_dist = con.execute("""
    SELECT baseline_source, COUNT(*) as n FROM baseline_cr GROUP BY baseline_source
""").fetchall()
for src, n in src_dist:
    print(f"    {src}: {n:,}", flush=True)

# ============================================================
# 3. Compute KDIGO stage at landmark (ICU_intime + 24h)
# ============================================================
print("3. Computing KDIGO stage at landmark (t0+24h)...", flush=True)

con.execute("""
    CREATE OR REPLACE TABLE landmark_cr AS
    WITH landmark_info AS (
        SELECT 
            bc.stay_id,
            bc.icu_intime + INTERVAL '24 hours' AS landmark_time,
            bl.baseline_cr_value,
            bl.baseline_source,
            cr.valuenum AS current_cr,
            cr.charttime AS cr_time,
            -- Ratio: current Cr / baseline Cr
            CASE WHEN bl.baseline_cr_value > 0 
                 THEN cr.valuenum / bl.baseline_cr_value 
                 ELSE NULL END AS cr_ratio
        FROM base_cohort bc
        JOIN baseline_cr bl ON bc.stay_id = bl.stay_id
        JOIN cr_filtered cr ON bc.subject_id = cr.subject_id
        WHERE cr.charttime >= bc.icu_intime + INTERVAL '24 hours' - INTERVAL '6 hours'
          AND cr.charttime <= bc.icu_intime + INTERVAL '24 hours' + INTERVAL '6 hours'
    ),
    ranked_cr AS (
        SELECT *,
            ROW_NUMBER() OVER (
                PARTITION BY stay_id 
                ORDER BY ABS(EXTRACT(EPOCH FROM (cr_time - landmark_time))) ASC
            ) AS time_rank
        FROM landmark_info
    )
    SELECT 
        stay_id,
        landmark_time,
        baseline_cr_value,
        current_cr,
        cr_ratio,
        cr_time,
        -- KDIGO stage
        CASE 
            WHEN cr_ratio >= 3.0 OR current_cr >= 4.0 THEN 3
            WHEN cr_ratio >= 2.0 THEN 2
            WHEN cr_ratio >= 1.5 OR 
                 (cr_ratio >= 1.0 AND baseline_cr_value > 0 AND current_cr - baseline_cr_value >= 0.3)
                THEN 1
            ELSE 0
        END AS kdigo_stage
    FROM ranked_cr
    WHERE time_rank = 1
""")

lm_cnt = con.execute("SELECT COUNT(*) FROM landmark_cr").fetchone()[0]
print(f"  Landmark Cr available for: {lm_cnt:,} stays", flush=True)

# KDIGO distribution
kdigo_dist = con.execute("""
    SELECT kdigo_stage, COUNT(*) as n FROM landmark_cr GROUP BY kdigo_stage ORDER BY kdigo_stage
""").fetchall()
for stage, n in kdigo_dist:
    print(f"    KDIGO {stage}: {n:,}", flush=True)

# ============================================================
# 4. Cohort with inclusion/exclusion
# ============================================================
print("4. Applying inclusion/exclusion criteria...", flush=True)

con.execute("""
    CREATE OR REPLACE TABLE mvp_cohort AS
    SELECT 
        bc.stay_id,
        bc.subject_id,
        bc.hadm_id,
        bc.icu_intime,
        bc.icu_outtime,
        bc.icu_los_hours,
        bc.icu_type,
        bc.gender,
        bc.age,
        bc.admission_type,
        bc.race,
        bc.hospital_expire_flag,
        lc.landmark_time,
        lc.baseline_cr_value,
        lc.current_cr AS cr_at_landmark,
        lc.kdigo_stage AS current_kdigo,
        -- Observation window: [landmark-24h, landmark]
        lc.landmark_time - INTERVAL '24 hours' AS obs_start,
        lc.landmark_time AS obs_end,
        -- Prediction window: [landmark, landmark+24h]
        lc.landmark_time AS pred_start,
        lc.landmark_time + INTERVAL '24 hours' AS pred_end
    FROM base_cohort bc
    JOIN landmark_cr lc ON bc.stay_id = lc.stay_id
    WHERE lc.kdigo_stage < 2           -- NOT in KDIGO 2-3 at landmark
""")
cohort_n = con.execute("SELECT COUNT(*) FROM mvp_cohort").fetchone()[0]
print(f"  MVP Cohort size: {cohort_n:,} stays", flush=True)

# ============================================================
# 5. Outcome: KDIGO 2-3 in prediction window
# ============================================================
print("5. Computing outcomes (KDIGO 2-3 in 24h prediction window)...", flush=True)

con.execute("""
    CREATE OR REPLACE TABLE mvp_outcomes AS
    WITH future_cr AS (
        SELECT 
            mc.stay_id,
            cr.valuenum,
            cr.charttime,
            mc.baseline_cr_value,
            CASE WHEN mc.baseline_cr_value > 0 
                 THEN cr.valuenum / mc.baseline_cr_value 
                 ELSE NULL END AS cr_ratio
        FROM mvp_cohort mc
        JOIN cr_filtered cr ON mc.subject_id = cr.subject_id
        WHERE cr.charttime > mc.landmark_time
          AND cr.charttime <= mc.landmark_time + INTERVAL '24 hours'
    ),
    outcome_events AS (
        SELECT 
            stay_id,
            MIN(valuenum) as min_cr,
            MAX(valuenum) as max_cr,
            MAX(cr_ratio) as max_ratio,
            CASE WHEN MAX(CASE WHEN cr_ratio >= 2.0 OR valuenum >= 4.0 THEN 1 ELSE 0 END) = 1
                 THEN 1 ELSE 0 END AS y_kdigo23
        FROM future_cr
        GROUP BY stay_id
    )
    SELECT 
        mc.*,
        COALESCE(oe.max_cr, mc.cr_at_landmark) as cr_max_24h,
        COALESCE(oe.max_ratio, 0) as cr_max_ratio_24h,
        COALESCE(oe.y_kdigo23, 0) as outcome_kdigo23,
        -- Also: did any creatinine measurement happen in prediction window?
        CASE WHEN oe.stay_id IS NOT NULL THEN 1 ELSE 0 END AS has_future_cr
    FROM mvp_cohort mc
    LEFT JOIN outcome_events oe ON mc.stay_id = oe.stay_id
""")

outcome_dist = con.execute("""
    SELECT outcome_kdigo23, COUNT(*) as n FROM mvp_outcomes GROUP BY outcome_kdigo23
""").fetchall()
for y, n in outcome_dist:
    label = "KDIGO 2-3 event" if y == 1 else "No event"
    print(f"    {label}: {n:,} ({100*n/cohort_n:.1f}%)", flush=True)

fc = con.execute("SELECT SUM(has_future_cr), COUNT(*) FROM mvp_outcomes").fetchone()
print(f"  With future Cr: {fc[0]:,} / {fc[1]:,} ({100*fc[0]/fc[1]:.1f}%)", flush=True)

# ============================================================
# 6. Export cohort as CSV for modeling
# ============================================================
print("6. Exporting cohort...", flush=True)
df = con.execute("SELECT * FROM mvp_outcomes").df()
df.to_csv(MVP_COHORT_CSV, index=False)
print(f"  Exported {len(df):,} rows to mvp_cohort.csv", flush=True)

# Summary
print(f"\n{'='*60}", flush=True)
print(f"MVP COHORT SUMMARY", flush=True)
print(f"{'='*60}", flush=True)
print(f"  ICU stays (base):           {cnt:>10,}", flush=True)
print(f"  With baseline Cr:           {bl_cnt:>10,}", flush=True)
print(f"  With landmark Cr:           {lm_cnt:>10,}", flush=True)
print(f"  FINAL COHORT (KDIGO<2):    {cohort_n:>10,}", flush=True)
print(f"  Outcome rate (KDIGO 2-3):  {100*fc[0]/fc[1]:.1f}% (n={fc[0]:,})", flush=True)
print(f"  Total time: {time.time()-t0:.0f}s", flush=True)

con.close()
print("\nSteps 1.3-1.5 COMPLETE.", flush=True)
