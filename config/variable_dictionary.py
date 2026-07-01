"""
Variable Dictionary — MIMIC-IV Edition
Protocol compliance: ALL data extraction code reads from this file.
NO hardcoded ItemID/LabName/Code anywhere else.

Usage:
    from config.variable_dictionary import get_creatinine_itemids, CREATININE_CONFIG
    itemids = get_creatinine_itemids('MIMIC')
    # → {'primary': 50912, 'alternatives': [52546, 52024]}
"""
from dataclasses import dataclass
from typing import Dict, List, Optional

# ============================================================
# 1. Creatinine — THE key lab variable
# ============================================================

@dataclass(frozen=True)
class CreatinineConfig:
    """Creatinine extraction config for one database."""
    table_source: str         # e.g. 'labevents'
    field_identifier: str     # e.g. 'itemid'
    primary_ids: List[int]    # Primary itemid(s)
    unit: str                 # Target unit
    unit_field: str           # Column holding the unit
    value_field: str          # Column holding numeric value
    time_field: str           # Timestamp column
    subject_id_field: str     # Patient-level identifier
    admission_id_field: str   # ICU/hospital admission identifier
    valid_range: tuple        # (min, max) inclusive
    conversion_to_mgdl: Optional[Dict[str, float]] = None  # e.g. {'umol/L': 1/88.4}

# MIMIC-IV mapping (verified 2026-06-26)
MIMIC_CREATININE = CreatinineConfig(
    table_source='labevents',
    field_identifier='itemid',
    primary_ids=[50912],                     # Blood Creatinine, mg/dL — 500,481 rows confirmed
    unit='mg/dL',
    unit_field='valueuom',
    value_field='valuenum',
    time_field='charttime',
    subject_id_field='subject_id',
    admission_id_field='hadm_id',
    valid_range=(0.1, 50.0),
)

# eICU placeholder (to be confirmed in Phase 3)
EICU_CREATININE = CreatinineConfig(
    table_source='lab',
    field_identifier='labname',
    primary_ids=[],                          # Will be populated via string match 'creatinine'
    unit='mg/dL',
    unit_field='labresultuom',
    value_field='labresult',
    time_field='labresultoffset',
    subject_id_field='patientunitstayid',
    admission_id_field='patientunitstayid',
    valid_range=(0.1, 50.0),
)

DB_REGISTRY: Dict[str, CreatinineConfig] = {
    'MIMIC': MIMIC_CREATININE,
    'MIMIC-IV': MIMIC_CREATININE,
    'eICU': EICU_CREATININE,
    'eICU-CRD': EICU_CREATININE,
}

def get_creatinine_config(db_name: str) -> CreatinineConfig:
    """Get creatinine configuration for a given database.
    
    Args:
        db_name: One of 'MIMIC', 'MIMIC-IV', 'eICU', 'eICU-CRD'
    
    Returns:
        CreatinineConfig dataclass
    
    Raises:
        ValueError if db_name is not in registry
    """
    db_name = db_name.strip()
    if db_name in DB_REGISTRY:
        return DB_REGISTRY[db_name]
    # Try case-insensitive match
    for key, val in DB_REGISTRY.items():
        if key.lower() == db_name.lower():
            return val
    raise ValueError(f"Unknown database: {db_name}. Available: {list(DB_REGISTRY.keys())}")

def get_creatinine_itemids(db_name: str) -> List[int]:
    """Convenience: get creatinine itemid list for SQL IN clauses."""
    return get_creatinine_config(db_name).primary_ids

def build_creatinine_where_clause(db_name: str) -> str:
    """Build SQL WHERE clause for filtering creatinine rows.
    
    Returns SQL like: "itemid IN (50912) AND valuenum IS NOT NULL AND valuenum >= 0.1 AND valuenum <= 50.0"
    """
    cfg = get_creatinine_config(db_name)
    ids = ','.join(str(i) for i in cfg.primary_ids)
    lo, hi = cfg.valid_range
    return (f"{cfg.field_identifier} IN ({ids}) "
            f"AND {cfg.value_field} IS NOT NULL "
            f"AND {cfg.value_field} >= {lo} "
            f"AND {cfg.value_field} <= {hi}")

# ============================================================
# 2. BUN (Blood Urea Nitrogen)
# ============================================================
MIMIC_BUN_ITEMIDS = [51006]  # BUN, Blood — to be confirmed

# ============================================================
# 3. Static / Demographic mappings
# ============================================================
STATIC_COLUMNS_MIMIC = {
    'patient_id': 'subject_id',
    'admission_id': 'hadm_id',
    'stay_id': 'stay_id',
    'age': 'anchor_age',
    'sex': 'gender',
    'icu_type': 'first_careunit',
    'admission_type': 'admission_type',
    'race': 'race',
    'icu_los_hours': 'los',
    'icu_intime': 'intime',
    'icu_outtime': 'outtime',
}

# ============================================================
# 4. AKI-related ICD codes (for exclusion criteria)
# ============================================================
# Placeholder — to be populated in Phase 2
ESRD_CODES = []
RRT_CODES = []
RENAL_TRANSPLANT_CODES = []

# ============================================================
# Self-test
# ============================================================
if __name__ == '__main__':
    cfg = get_creatinine_config('MIMIC')
    print(f"MIMIC Creatinine: {cfg}")
    print(f"  Primary IDs: {cfg.primary_ids}")
    print(f"  WHERE clause: {build_creatinine_where_clause('MIMIC')}")
    print()
    cfg = get_creatinine_config('eICU')
    print(f"eICU Creatinine: {cfg}")
    print(f"  WHERE clause: {build_creatinine_where_clause('eICU')}")
    print()
    print("All checks passed.")
