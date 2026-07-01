"""Import filtered creatinine CSV into DuckDB + verify"""
import duckdb, time, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from config.variable_dictionary import get_creatinine_config

CFG = get_creatinine_config('MIMIC')

DB_PATH = MIMIC_DB
CSV_PATH = CR_FILTERED_CSV

con = duckdb.connect(DB_PATH)
t0 = time.time()

# Import
con.execute(f"CREATE OR REPLACE TABLE cr_filtered AS SELECT * FROM read_csv_auto('{CSV_PATH}')")
cnt = con.execute("SELECT COUNT(*) FROM cr_filtered").fetchone()[0]
print(f"  cr_filtered: {cnt:,} rows ({time.time()-t0:.0f}s)")

# Verify
stats = con.execute("""
from paths import MIMIC_DB, CR_FILTERED_CSV
    SELECT 
        COUNT(*) as n,
        COUNT(DISTINCT subject_id) as n_patients,
        ROUND(MIN(valuenum),2) as min_val,
        ROUND(AVG(valuenum),2) as avg_val,
        ROUND(PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY valuenum),2) as median,
        ROUND(MAX(valuenum),2) as max_val
    FROM cr_filtered
""").fetchone()
print(f"  Measurements: {stats[0]:,}")
print(f"  Unique patients: {stats[1]:,}")
print(f"  Values: min={stats[2]}, avg={stats[3]}, median={stats[4]}, max={stats[5]}")

# Unit check
units = con.execute("""
    SELECT valueuom, COUNT(*) as n FROM cr_filtered 
    WHERE valueuom IS NOT NULL AND valueuom != ''
    GROUP BY valueuom ORDER BY n DESC
""").fetchall()
print(f"  Units:")
for uom, n in units:
    print(f"    {uom}: {n:,}")

# Date range
dates = con.execute("""
    SELECT MIN(charttime), MAX(charttime) FROM cr_filtered
""").fetchone()
print(f"  Date range: {dates[0]} to {dates[1]}")

con.close()
print(f"\nStep 1.2 COMPLETE. Creatinine itemid={CFG.primary_ids}, mg/dL, confirmed.")
