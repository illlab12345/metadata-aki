"""
Step 1.1: Create DuckDB database and import MIMIC-IV v3.1 data
Uses unified variable dictionary — no hardcoded ItemIDs
"""
import sys, os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.dirname(_SCRIPT_DIR) if os.path.basename(_SCRIPT_DIR) in ("scripts", "support") else _SCRIPT_DIR
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)
import duckdb
import os
from paths import MIMIC_SRC, MIMIC_DB
import time

MIMIC_BASE = MIMIC_SRC
DB_PATH = MIMIC_DB

# Remove existing DB if any
if os.path.exists(DB_PATH):
    os.remove(DB_PATH)

con = duckdb.connect(DB_PATH)

# ============================================================
# HOSP schema tables
# ============================================================
hosp_tables = {
    "patients": os.path.join(MIMIC_BASE, "hosp", "patients.csv.gz"),
    "admissions": os.path.join(MIMIC_BASE, "hosp", "admissions.csv.gz"),
    "transfers": os.path.join(MIMIC_BASE, "hosp", "transfers.csv.gz"),
    "diagnoses_icd": os.path.join(MIMIC_BASE, "hosp", "diagnoses_icd.csv.gz"),
    "d_icd_diagnoses": os.path.join(MIMIC_BASE, "hosp", "d_icd_diagnoses.csv.gz"),
    "d_labitems": os.path.join(MIMIC_BASE, "hosp", "d_labitems.csv.gz"),
    "labevents": os.path.join(MIMIC_BASE, "hosp", "labevents.csv.gz"),
}

print("=" * 60)
print("Importing HOSP schema...")
for tbl, path in hosp_tables.items():
    t0 = time.time()
    sz_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"  {tbl:25s} ({sz_mb:8.1f} MB)...", end=" ", flush=True)
    con.execute(f"CREATE TABLE {tbl} AS SELECT * FROM read_csv_auto('{path}')")
    cnt = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
    cols = con.execute(f"SELECT COUNT(*) FROM information_schema.columns WHERE table_name='{tbl}'").fetchone()[0]
    print(f"{cnt:>10,} rows, {cols} cols, {time.time()-t0:.1f}s")

# ============================================================
# ICU schema tables
# ============================================================
icu_tables = {
    "icustays": os.path.join(MIMIC_BASE, "icu", "icustays.csv.gz"),
    "d_items": os.path.join(MIMIC_BASE, "icu", "d_items.csv.gz"),
    "chartevents": os.path.join(MIMIC_BASE, "icu", "chartevents.csv.gz"),
    "outputevents": os.path.join(MIMIC_BASE, "icu", "outputevents.csv.gz"),
    "inputevents": os.path.join(MIMIC_BASE, "icu", "inputevents.csv.gz"),
}

print("=" * 60)
print("Importing ICU schema...")
for tbl, path in icu_tables.items():
    t0 = time.time()
    sz_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"  {tbl:25s} ({sz_mb:8.1f} MB)...", end=" ", flush=True)
    con.execute(f"CREATE TABLE {tbl} AS SELECT * FROM read_csv_auto('{path}')")
    cnt = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
    cols = con.execute(f"SELECT COUNT(*) FROM information_schema.columns WHERE table_name='{tbl}'").fetchone()[0]
    print(f"{cnt:>10,} rows, {cols} cols, {time.time()-t0:.1f}s")

# ============================================================
# Create indexes for performance
# ============================================================
print("=" * 60)
print("Creating indexes...")
indexes = [
    "CREATE INDEX idx_pat ON patients(subject_id)",
    "CREATE INDEX idx_adm_subject ON admissions(subject_id)",
    "CREATE INDEX idx_adm_hadm ON admissions(hadm_id)",
    "CREATE INDEX idx_adm_time ON admissions(admittime)",
    "CREATE INDEX idx_trans_subject ON transfers(subject_id)",
    "CREATE INDEX idx_trans_hadm ON transfers(hadm_id)",
    "CREATE INDEX idx_diag_subject ON diagnoses_icd(subject_id)",
    "CREATE INDEX idx_diag_hadm ON diagnoses_icd(hadm_id)",
    "CREATE INDEX idx_lab_subject ON labevents(subject_id)",
    "CREATE INDEX idx_lab_hadm ON labevents(hadm_id)",
    "CREATE INDEX idx_lab_itemid ON labevents(itemid)",
    "CREATE INDEX idx_lab_charttime ON labevents(charttime)",
    "CREATE INDEX idx_icu_subject ON icustays(subject_id)",
    "CREATE INDEX idx_icu_hadm ON icustays(hadm_id)",
    "CREATE INDEX idx_icu_stay ON icustays(stay_id)",
    "CREATE INDEX idx_ce_stay ON chartevents(stay_id)",
    "CREATE INDEX idx_ce_itemid ON chartevents(itemid)",
    "CREATE INDEX idx_ce_charttime ON chartevents(charttime)",
    "CREATE INDEX idx_out_stay ON outputevents(stay_id)",
    "CREATE INDEX idx_inp_stay ON inputevents(stay_id)",
]
for sql in indexes:
    con.execute(sql)

# ============================================================
# Verify
# ============================================================
print("=" * 60)
print("Verification — row counts:")
for tbl in list(hosp_tables.keys()) + list(icu_tables.keys()):
    cnt = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
    print(f"  {tbl:25s}: {cnt:>12,}")

con.close()
print("\nStep 1.1 complete.")
print(f"Database: {DB_PATH}")
