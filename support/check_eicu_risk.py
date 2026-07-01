import sys, os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.dirname(_SCRIPT_DIR) if os.path.basename(_SCRIPT_DIR) in ("scripts", "support") else _SCRIPT_DIR
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)
from paths import DATA_DIR
import duckdb
c = duckdb.connect(EICU_DB, read_only=True)
r = c.execute("PRAGMA table_info('eicu_lm')").fetchall()
for col in r:
    print(f"  {col[1]:30s} {col[2]}")
c.close()
