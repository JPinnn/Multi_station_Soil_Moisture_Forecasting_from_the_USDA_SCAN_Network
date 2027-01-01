# Multi-station Soil Moisture Forecasting from the USDA SCAN Sensor Network

Code, processed data and results for the paper

> **Multi-station Soil Moisture Forecasting for Precision Agriculture and Drought Monitoring from the USDA SCAN Sensor Network**
> Thien Bao Nguyen, Hai Nam Duong, Tien Dat Huynh, Quoc Di Tran, and Thu Le. FPT University, Vietnam.
> Accepted at TAIMMA 2027.

## Overview

Every morning at 06:00 local standard time, the models forecast the change in 20-cm soil moisture over the next **24 h** and **72 h** at **22 stations** of the USDA Soil Climate Analysis Network (SCAN) in the U.S. Great Plains (TX, OK, KS, NE, CO, NM), using hourly data from 2019 to 2025. Forecasts are scored by their skill relative to persistence, i.e. the percentage reduction in mean absolute error compared with assuming no change.

The study asks how much of the skill lost to unknown future rainfall can be recovered, and from which source:

- **Rainfall forecasts** from the NOAA Global Forecast System (GFS), compared with an oracle that is given the observed future rainfall.
- **Wetting-front features** from the shallow sensors at 5 and 10 cm.
- **Static soil properties** from SSURGO, compared with a placebo of random station constants.

The forecasts are also evaluated as irrigation and drought warnings in a proxy decision experiment.

## Main results

Skill relative to persistence (%), mean of five seeds:

| Evaluation | Base (A) | + GFS (B) | Final (F) | Oracle |
|---|---:|---:|---:|---:|
| 24 h, test year 2024 | 10.9 | 12.0 | **13.2** | 18.1 |
| 24 h, extra year 2025 | 12.9 | 13.1 | **14.5** | 17.0 |
| 72 h, test year 2024 | 13.9 | 16.9 | **16.9** | 27.7 |
| 72 h, extra year 2025 | 14.9 | 16.0 | **15.9** | 25.4 |

- The final model closes 32% (24 h) and 22% (72 h) of the gap between the base model and the oracle.
- On the test year, the SSURGO soil properties add no more skill than random station constants, and they reduce skill at held-out stations. They are not used in the final model.
- For irrigation triggers 72 h ahead, the final model reaches a critical success index (CSI) of 0.51, against 0.24 for climatology and 0.52 for a simple trend rule. For drought onset it reaches 0.36, against 0.20 and 0.28.

## Repository structure

```
├── src/                  analysis notebooks (Steps 1-10) and shared functions (stage2.py)
├── sql/queries.sql       DuckDB queries that build the feature table
├── data/processed/       cleaned data, features and model predictions
├── data/raw/             raw SSURGO query result
├── report/               result tables (table_*.csv) and figures (fig_*.png) of every step
├── paper/                additional experiments reported in the paper
├── dashboard/            interactive HTML and Tableau dashboards
└── REPRODUCIBILITY.md    where each artefact behind the paper is kept
```

| Step | Notebook in `src/` | Content |
|---|---|---|
| 1 | `Buoc1_chuyen_dinh_dang.ipynb` | Convert the raw SCAN download to a long table |
| 2 | `Buoc2_lam_sach.ipynb` | Quality control and selection of 22 of the 35 stations |
| 3 | `Buoc3_SQL_dac_trung.ipynb` | Exploratory queries and feature table (DuckDB) |
| 4 | `Buoc4_chia_du_lieu.ipynb` | Year-based splits and targets |
| 5 | `Buoc5_hinh_RQ1.ipynb` | Soil moisture by depth, season and rain event |
| 6 | `Buoc6_mo_hinh.ipynb` | Baseline models, held-out stations, SHAP analysis |
| 7a-7d | `Buoc7a_...` to `Buoc7d_...` | GFS rainfall forecasts and oracle analysis |
| 8a-8c | `Buoc8a_...` to `Buoc8c_...` | SSURGO soil properties with placebo; wetting-front features |
| 9 | `Buoc9_mo_hinh_gop.ipynb` | Final model |
| 10 | `Buoc10_danh_gia_nong_nghiep.ipynb` | Irrigation and drought warnings |

The comments inside the notebooks are in Vietnamese. The scripts of the additional experiments, in `paper/extra_experiments/`, include the causal replay of the inputs, tuning inside each held-out-station fold, forecasts at 10 and 50 cm, uncertainty and interval coverage.

## Getting started

1. Install Python 3.11 and the dependencies: `pip install -r requirements.txt`.
2. Run everything from the **repository root**, because paths are relative to it. In a notebook, add `import os; os.chdir("..")` to the first cell.
3. Run the notebooks in order. Most steps from Step 3 onwards can start directly from `data/processed/`; Steps 1, 2 and 7b need the raw files below.

The raw SCAN file (124 MB) and GFS files (785 MB) are too large for this repository:

| Data | Source | Location |
|---|---|---|
| Hourly SCAN data, 2019-2025, 35 stations | USDA NRCS SCAN Report Generator | `data/raw/SCAN_hourly_2019-2025_wide_filled.csv` |
| GFS 0.25° precipitation forecasts | NSF NCAR GDEX, dataset d084001; request details in `src/Buoc7a_lay_du_lieu_GFS.ipynb` | `data/raw/*.grib2.nc.tar` |
| SSURGO soil properties (included) | USDA NRCS Soil Data Access | `data/raw/soil_ssurgo_raw.csv` |

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for data versions, cleaning logs, splits, feature-selection logs and predictions.

## Data sources

- Schaefer, G. L., Cosh, M. H., and Jackson, T. J. (2007). The USDA Natural Resources Conservation Service Soil Climate Analysis Network (SCAN). *Journal of Atmospheric and Oceanic Technology*, 24(12), 2073-2077.
- National Centers for Environmental Prediction. NCEP GFS 0.25 Degree Global Forecast Grids Historical Archive. NSF NCAR Geoscience Data Exchange, d084001.
- Soil Survey Staff, USDA NRCS. Soil Survey Geographic (SSURGO) Database.
