# Measurement-process metadata does not add incremental predictive value for acute kidney injury beyond clinical features

**Code repository for JAMIA submission**

---

## 1. System requirements

- **Python** 3.10+
- **DuckDB** >= 0.8 (automatically installed via pip)
- **Operating system**: tested on Windows 10/11 and Ubuntu 22.04
- **RAM**: 16 GB minimum (the MIMIC-IV labevents table requires ~12 GB when fully loaded)

## 2. Installation

```bash
pip install -r requirements.txt
```

Key dependencies: `duckdb`, `pandas`, `numpy`, `scikit-learn`, `scipy`, `joblib`.  If you wish to reproduce the LightGBM appendix, also install `lightgbm` (not in the core requirements).

## 3. Data access

The MIMIC-IV (v3.1) and eICU Collaborative Research Database (v2.0) are available through [PhysioNet](https://physionet.org) under a data-use agreement.  After obtaining credentials:

1. Download MIMIC-IV v3.1 CSV.GZ files  
2. Download eICU v2.0 CSV.GZ files  
3. Place them in a `RAW_ROOT` directory (default: the parent of this project folder)

**Expected directory layout:**

```
RAW_ROOT/
├── mimic-iv_3.1/
│   └── mimic-iv-3.1/
│       ├── hosp/
│       │   ├── patients.csv.gz
│       │   ├── admissions.csv.gz
│       │   ├── labevents.csv.gz
│       │   └── ...
│       └── icu/
│           ├── icustays.csv.gz
│           ├── chartevents.csv.gz
│           └── ...
└── eicu_collaborative_research_database_2.0/
    └── base/
        ├── patient.csv.gz
        ├── lab.csv.gz
        └── ...
```

## 4. Configuration

Edit `paths.py` to set `DATA_ROOT` and `RAW_ROOT` if your directory layout differs from the default.  Alternatively, set environment variables:

```bash
export JAMIA_DATA_ROOT=/path/to/output
export JAMIA_RAW_ROOT=/path/to/raw
```

Run `python paths.py` to verify that all paths exist.

## 5. Pipeline overview

Scripts should be run **in numbered order**.  Steps 1–6 run the MIMIC-IV derivation pipeline; Steps 7–14 run the eICU external validation and all sensitivity analyses.

### 5.1 MIMIC-IV derivation (Steps 1–6)

| # | Script | Description | Estimated runtime |
|---|--------|-------------|-------------------|
| 01 | `scripts/01_import_mimic.py` | Import MIMIC-IV CSV.GZ files into DuckDB | ~5 min |
| 02 | `scripts/02_extract_creatinine.py` | Stream-extract creatinine from labevents | ~3 min |
| 03 | `scripts/03_import_creatinine.py` | Import filtered creatinine into DuckDB | ~1 min |
| 04 | `scripts/04_build_cohort.py` | Build AKI cohort with KDIGO staging, 24h landmark, outcomes | ~2 min |
| 05 | `scripts/05_model_dev.py` | Engineer features, train logistic regression Models 1–3, evaluate | ~30 s |
| 06 | `scripts/06_freeze_models.py` | Train & freeze canonical M1/M2/M3 (pure M features) | ~30 s |

### 5.2 eICU external validation (Steps 7–10)

| # | Script | Description | Estimated runtime |
|---|--------|-------------|-------------------|
| 07 | `scripts/07_import_eicu.py` | Import eICU tables (patient, hospital, creatinine) into DuckDB | ~2 min |
| 08 | `scripts/08_phase2_core.py` | Phase 2: MSS computation and perturbation analysis | ~5 min |
| 09 | `scripts/09_eicu_confirmatory.py` | eICU single-landmark confirmatory: cohort, features, bootstrap, calibration, MSS, Gates 3–4 | ~15 min |
| 10 | `scripts/10_eicu_dynamic.py` | eICU 6h sliding-window dynamic landmark: apply frozen MIMIC M1/M2/M3, bootstrap | ~10 min |

### 5.3 Sensitivity analyses (Steps 11–22)

| # | Script | Description |
|---|--------|-------------|
| 11 | `scripts/11_conditional_redundancy.py` | Three-layer conditional redundancy proof |
| 12 | `scripts/12_equivalence_tost.py` | TOST practical equivalence across three thresholds |
| 13 | `scripts/13_hospital_heterogeneity.py` | Per-hospital delta-Brier, DerSimonian-Laird meta-analysis |
| 14 | `scripts/14_mss_reporting.py` | Transparent negative-result MSS reporting |
| 15 | `scripts/15_appendix_lightgbm.py` | LightGBM replication (Appendix A4) |
| 16 | `scripts/16_appendix_rare_event.py` | Rare-event metrics (Appendix A5) |
| 17 | `scripts/17_appendix_hospital_criteria.py` | Revised hospital inclusion criteria (Appendix A7) |
| 18 | `scripts/18_sensitivity_null_brier.py` | Null Brier and Brier Skill Score (P0-1) |
| 19 | `scripts/19_sensitivity_lgb_cal.py` | LightGBM calibration tuning (P0-2A) |
| 20 | `scripts/20_sensitivity_lgb_eicu.py` | LightGBM eICU external validation (P0-2B) |
| 21 | `scripts/21_sensitivity_nested.py` | Nested clinical baseline richness (P0-3) |
| 22 | `scripts/22_sensitivity_taskA.py` | Task A control experiment (P0-4) |

### 5.4 Figure generation

| # | Script | Output |
|---|--------|--------|
| 23 | `scripts/23_figure2.py` | `figures/figure2_forest.{png,pdf}` — Incremental value forest plot |
| 24 | `scripts/24_figure4.py` | `figures/figure4_hospital_forest.{png,pdf}` — Hospital-specific forest plot |

### 5.5 Utility scripts

Utility scripts under `support/` compute the descriptive statistics reported in Table 1 and the supplementary results table:

| Script | Purpose |
|--------|---------|
| `support/cohort_stats.py` | Median windows-per-stay for MIMIC and eICU |
| `support/eicu_stats.py` | Mean windows-per-stay for eICU |
| `support/compute_auprc.py` | eICU single-landmark AUROC/AUPRC from raw tables |
| `support/fill_auprc.py` | Fill missing AUPRC cells in results table |
| `support/audit_taskA.py` | Reviewer-requested Task A correlation audit |
| `support/check_eicu_risk.py` | Windows-per-stay by hospital for Table 1 |

## 6. Output

All processed data, model files, and intermediate results are saved under `data/`.  
Figures (PNG at 400 dpi, plus vector PDF) are saved under `figures/`.

---

## Directory structure (after setup)

```
project/
├── README.md
├── paths.py
├── requirements.txt
├── aki_phenotype/          # KDIGO AKI criteria (Python module)
├── config/                 # Variable dictionary (Python module)
├── scripts/                # Numbered pipeline scripts (01–24)
├── support/                # Utility and statistics scripts
├── data/                   # Processed data, DuckDB, models (.pkl), .npz
├── figures/                # Output figures (.png, .pdf)
└── models/                 # Symlink to data/ for frozen models
```

---

## 7. Licence

This code is provided for academic reproducibility.  The MIMIC-IV and eICU databases are governed by their respective PhysioNet data-use agreements.
