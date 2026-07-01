"""
Centralised path configuration for the JAMIA AKI metadata analysis pipeline.
Edit this file to match your local environment before running any scripts.

All paths are derived from two root variables:
  DATA_ROOT — parent directory for processed data, models, and outputs
  RAW_ROOT  — parent directory for raw source databases (MIMIC-IV, eICU)

Usage in scripts:
    from paths import DATA_DIR, DB_DIR, MODEL_DIR, MIMIC_SRC, EICU_SRC, FIG_DIR

IMPORTANT: The MIMIC-IV and eICU databases require credentialed access through
PhysioNet (https://physionet.org). You must obtain approval before downloading
these datasets and place them in the directories specified below.
"""

import os

# ================================================================
# User-editable paths — change these to match your environment
# ================================================================

# Root for all processed/intermediate/output data
DATA_ROOT = os.environ.get("JAMIA_DATA_ROOT",
                            os.path.join(os.path.dirname(__file__), "data"))

# Root for raw source databases (MIMIC-IV CSV.GZ files, eICU CSV.GZ files)
RAW_ROOT = os.environ.get("JAMIA_RAW_ROOT",
                          os.path.join(os.path.dirname(__file__), ".."))

# ================================================================
# Derived paths (do not edit unless you customised the subdirectories)
# ================================================================

# Processed data directory
DATA_DIR = DATA_ROOT

# DuckDB database files
DB_DIR = DATA_DIR
MIMIC_DB = os.path.join(DB_DIR, "mimic.duckdb")
EICU_DB  = os.path.join(DB_DIR, "eicu.duckdb")

# Raw MIMIC-IV CSV.GZ files (expected layout after PhysioNet download)
#   mimic-iv-3.1/
#     hosp/  (patients.csv.gz, admissions.csv.gz, labevents.csv.gz, ...)
#     icu/   (icustays.csv.gz, chartevents.csv.gz, ...)
MIMIC_VERSION = "mimic-iv_3.1"
MIMIC_DIRNAME = "mimic-iv-3.1"
MIMIC_SRC      = os.path.join(RAW_ROOT, MIMIC_VERSION, MIMIC_DIRNAME)
MIMIC_HOSP_DIR = os.path.join(MIMIC_SRC, "hosp")
MIMIC_ICU_DIR  = os.path.join(MIMIC_SRC, "icu")

# Raw eICU CSV.GZ files (expected layout after PhysioNet download)
#   eicu_collaborative_research_database_2.0/
#     base/  (patient.csv.gz, lab.csv.gz, ...)
EICU_SRC      = os.path.join(RAW_ROOT, "eicu_collaborative_research_database_2.0", "base")

# Intermediate CSV outputs
CR_FILTERED_CSV = os.path.join(DATA_DIR, "cr_filtered.csv")
MVP_COHORT_CSV  = os.path.join(DATA_DIR, "mvp_cohort.csv")
MVP_PRED_CSV    = os.path.join(DATA_DIR, "mvp_predictions.csv")

# Frozen model files (.pkl)
MODEL_DIR = DATA_DIR

# NPZ results
PHASE2_MSS_NPZ        = os.path.join(DATA_DIR, "phase2_mss.npz")
PHASE4_P1_RESULTS_NPZ = os.path.join(DATA_DIR, "phase4_p1_results.npz")
PHASE4_P4_HOSP_CSV    = os.path.join(DATA_DIR, "phase4_p4_hospital_deltas.csv")

# Figures
FIG_DIR = os.path.join(os.path.dirname(__file__), "figures")

# ================================================================
# Validation helpers
# ================================================================

def check_dirs():
    """Print existence status of key paths.  Run once after editing config."""
    paths = {
        "MIMIC_SRC (must exist)":  MIMIC_SRC,
        "MIMIC_HOSP (must exist)": MIMIC_HOSP_DIR,
        "MIMIC_ICU (must exist)":  MIMIC_ICU_DIR,
        "EICU_SRC (must exist)":   EICU_SRC,
        "DATA_DIR (created if missing)": DATA_DIR,
        "FIG_DIR (created if missing)":  FIG_DIR,
    }
    for name, p in paths.items():
        exists = os.path.exists(p)
        flag   = "✓" if exists else "✗ (missing)"
        print(f"  {flag}  {name:40s}  {p}")
    # Create output dirs if needed
    for d in [DATA_DIR, FIG_DIR]:
        os.makedirs(d, exist_ok=True)

if __name__ == "__main__":
    check_dirs()
    print("\nTo use in scripts:")
    print("  from paths import DATA_DIR, DB_DIR, MIMIC_SRC, EICU_SRC, MIMIC_DB, EICU_DB, MODEL_DIR, FIG_DIR")
