"""
Step 1.2 v6: Stream-filter creatinine from labevents CSV.GZ, output CSV
Uses variable_dictionary.py for itemid — NO hardcoded IDs.
"""
from paths import MIMIC_HOSP_DIR, CR_FILTERED_CSV
import gzip, csv, os, time, sys
sys.path.insert(0, os.path.dirname(__file__))
from config.variable_dictionary import get_creatinine_config

SRC = os.path.join(MIMIC_HOSP_DIR, "labevents.csv.gz")
OUT = CR_FILTERED_CSV

cfg = get_creatinine_config('MIMIC')
TARGET_ITEMID = str(cfg.primary_ids[0])  # '50912'
VALID_MIN, VALID_MAX = cfg.valid_range

t0 = time.time()
print(f"Filtering creatinine (itemid={TARGET_ITEMID}, range [{VALID_MIN}, {VALID_MAX}]) from labevents.csv.gz...",
      flush=True)
sz_src = os.path.getsize(SRC) / (1024*1024)
print(f"  Source size: {sz_src:.0f} MB", flush=True)

total = 0
written = 0
with gzip.open(SRC, 'rt', encoding='utf-8', errors='replace') as fin:
    reader = csv.reader(fin)
    header = next(reader)
    
    with open(OUT, 'w', newline='', encoding='utf-8') as fout:
        writer = csv.writer(fout)
        # Write simplified header
        writer.writerow(['labevent_id','subject_id','hadm_id','charttime','valuenum','valueuom','ref_range_lower','ref_range_upper'])
        
        for row in reader:
            total += 1
            try:
                if row[4] == TARGET_ITEMID and row[9].strip():
                    val = float(row[9])
                    if VALID_MIN <= val <= VALID_MAX:
                        writer.writerow([
                            int(row[0]),           # labevent_id
                            int(row[1]),           # subject_id
                            row[2] if row[2] else '',  # hadm_id (can be null)
                            row[6],                # charttime
                            val,                   # valuenum
                            row[10] if row[10] else '',  # valueuom
                            row[11] if row[11] else '',  # ref_range_lower
                            row[12] if row[12] else '',   # ref_range_upper
                        ])
                        written += 1
            except (ValueError, IndexError):
                continue
            
            if total % 5000000 == 0 and total > 0:
                print(f"  Scanned {total/1e6:.0f}M rows, found {written:,} creatinine...", flush=True)

elapsed = time.time() - t0
print(f"\n  Scanned {total:,} total rows in {elapsed:.0f}s", flush=True)
print(f"  Found {written:,} valid creatinine measurements", flush=True)
print(f"  Written to {OUT}", flush=True)
print(f"  Size: {os.path.getsize(OUT)/1024/1024:.1f} MB", flush=True)

print("Step 1.2 extraction complete. Ready for DuckDB import.", flush=True)
