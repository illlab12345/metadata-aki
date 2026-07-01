import sys, os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.dirname(_SCRIPT_DIR) if os.path.basename(_SCRIPT_DIR) in ("scripts", "support") else _SCRIPT_DIR
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)
from paths import DATA_DIR, MIMIC_DB, EICU_DB
"""Compute median windows/stay for test sets."""
import duckdb, numpy as np

# --- MIMIC: identify test stays from chronological split ---
con = duckdb.connect(MIMIC_DB, read_only=True)
df = con.execute("SELECT stay_id, icu_intime FROM window_features").df()
con.close()

sort_key = df.groupby('stay_id')['icu_intime'].min()
sl_sorted = sorted(sort_key.index, key=lambda s: sort_key[s])
n = len(sl_sorted)
te_s = set(sl_sorted[int(n*0.8):])
te_mask = df['stay_id'].isin(te_s)
wc_mimic = df.loc[te_mask].groupby('stay_id').size()
print(f"MIMIC test: {len(wc_mimic)} stays, {wc_mimic.sum()} windows, median={np.median(wc_mimic.values):.0f}, mean={np.mean(wc_mimic.values):.1f}")

# --- eICU dynamic: from P1 log ---
# Test: 206,532 windows from 23,058 stays
# Need to reconstruct. The phase4_p1_v2 is the eICU dynamic validation.
# Let's approximate from hospital-level data in phase4_a7 log.
# Each hospital in test set: we know n_win, n_pt (patients=stays)
# Table from A7:
hosp_data = [
    (403,1345,218), (404,1968,249), (407,5162,472), (411,12341,1541),
    (413,8283,1124), (416,12182,1452), (417,8691,1073), (419,2068,280),
    (420,37284,3539), (421,3608,391), (422,2333,235), (424,2269,275),
    (429,1910,201), (434,1856,212), (435,6908,900), (440,6424,910),
    (443,26967,2657), (444,5701,747), (449,14514,1485), (452,3923,529),
    (458,23410,2504), (459,2383,302),
]
total_win = sum(h[1] for h in hosp_data)
total_stay = sum(h[2] for h in hosp_data)
# Mean windows per stay per hospital:
hospital_means = [h[1]/h[2] for h in hosp_data]
print(f"\neICU dynamic test (22 qualifying hospitals):")
print(f"  stays={total_stay}, windows={total_win}")
print(f"  Overall mean windows/stay={total_win/total_stay:.1f}")
print(f"  Per-hospital mean range: [{min(hospital_means):.1f}, {max(hospital_means):.1f}]")

# For median windows/stay, we don't have per-stay data for eICU.
# But the phase4_p1_v2 log says 206,532 windows from 23,058 stays.
# Mean = 206,532/23,058 = 8.96
# From overall MIMIC: 41,600/4,571=9.1, median=5
# From MIMIC test: 8,293/915=9.06, median=?
# In MIMIC, mean≈9 and median≈5-7 seems plausible given skewed distribution.
print(f"\neICU dynamic total test: 23,058 stays, 206,532 windows, mean=206532/23058={206532/23058:.1f}")
print(f"  (median needs per-stay data from eICU pipeline)")
