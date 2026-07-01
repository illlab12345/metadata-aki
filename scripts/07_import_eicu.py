"""
Phase 3: eICU import v5 — DuckDB filtered import with correct column mapping
"""
import sys, os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.dirname(_SCRIPT_DIR) if os.path.basename(_SCRIPT_DIR) in ("scripts", "support") else _SCRIPT_DIR
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)
from paths import EICU_SRC, EICU_DB
import duckdb, os, time

EICU_BASE = EICU_SRC
DB_PATH = EICU_DB

if os.path.exists(DB_PATH):
    os.remove(DB_PATH)

con = duckdb.connect(DB_PATH)
con.execute("SET memory_limit='8GB'")
con.execute("SET threads=4")
t0 = time.time()

# patient + hospital
print("patient...", flush=True)
con.execute(f"""CREATE TABLE patient AS SELECT * FROM read_csv_auto('{os.path.join(EICU_BASE,"patient.csv.gz")}')""")
print(f"  {con.execute('SELECT COUNT(*) FROM patient').fetchone()[0]:,} rows", flush=True)

print("hospital...", flush=True)
con.execute(f"""CREATE TABLE hospital AS SELECT * FROM read_csv_auto('{os.path.join(EICU_BASE,"hospital.csv.gz")}')""")
print(f"  {con.execute('SELECT COUNT(*) FROM hospital').fetchone()[0]:,} rows", flush=True)

# lab: use read_csv with explicit column names (all 10), filter creatinine
# Then cast only needed columns
print("\nlab (creatinine only)...", flush=True)
t1 = time.time()

lab_path = os.path.join(EICU_BASE, "lab.csv.gz")

# DuckDB read_csv works with CSV.GZ natively — use header=true, auto-detect schema
# Filter during import via WHERE clause
con.execute(f"""
    CREATE TABLE cr_eicu AS
    SELECT 
        CAST(patientunitstayid AS INTEGER) AS patientunitstayid,
        CAST(labresultoffset AS DOUBLE) AS cr_offset_minutes,
        CAST(labresult AS DOUBLE) AS valuenum,
        CAST(labresultoffset AS DOUBLE) / 60.0 AS cr_offset_hours
    FROM read_csv_auto('{lab_path}')
    WHERE LOWER(labname) = 'creatinine'
      AND labresult IS NOT NULL
      AND TRY_CAST(labresult AS DOUBLE) IS NOT NULL
      AND TRY_CAST(labresult AS DOUBLE) > 0
      AND TRY_CAST(labresult AS DOUBLE) < 100
""")

cr_cnt = con.execute("SELECT COUNT(*) FROM cr_eicu").fetchone()[0]
cr_pat = con.execute("SELECT COUNT(DISTINCT patientunitstayid) FROM cr_eicu").fetchone()[0]
print(f"  {cr_cnt:,} Cr measurements, {cr_pat:,} stays ({time.time()-t1:.0f}s)", flush=True)

# Cohort stats
cs = con.execute("""
    WITH eligible AS (
        SELECT *,
            CASE WHEN age='> 89' THEN 91.4 ELSE TRY_CAST(age AS DOUBLE) END AS age_num,
            TRY_CAST(unitdischargeoffset AS DOUBLE) AS los_min
        FROM patient WHERE age != ''
    )
    SELECT COUNT(*), COUNT(DISTINCT hospitalid), ROUND(AVG(age_num),1)
    FROM eligible WHERE age_num >= 18 AND los_min >= 1440
""").fetchone()
print(f"\nAge>=18, LOS>=24h: {cs[0]:,} stays from {cs[1]} hospitals, mean age {cs[2]}", flush=True)

con.close()
print(f"\nDB saved: {DB_PATH} ({os.path.getsize(DB_PATH)/1024/1024:.0f}MB)")
print(f"Total: {(time.time()-t0)/60:.1f}min")
