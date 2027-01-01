# Reproducibility index

Paper: *Multi-station Soil Moisture Forecasting for Precision Agriculture and Drought Monitoring from the USDA SCAN Sensor Network* (TAIMMA 2027, paper 514).
This page lists where each artefact needed to check or reproduce the results is kept.

## Stations and data versions

| Item | File / source |
|---|---|
| 22 selected stations, coordinates, elevation, region | `report/table_stations_selected_meta.csv` |
| Completeness of all 35 candidate stations, reason for exclusion | `report/table_station_completeness.csv`, `report/table_station_selection_sensitivity.csv` |
| SCAN hourly data, 2019-01-01 00:00 to 2025-12-31 23:00 (local standard time), 35 stations | USDA NRCS SCAN Report Generator (see `src/Buoc1_chuyen_dinh_dang.ipynb`); station coordinates from the AWDB API, queried 13 October 2026. The file used, `SCAN_hourly_2019-2025_wide_filled.csv` (61,368 hours x 582 columns), is too large for this repository; SHA-256 `3d76c60c6089161b195b68ff3355ab4815fc4b4c4f4b764810bd29ce0ef78f0a` |
| SSURGO soil properties at the 22 stations | USDA NRCS Soil Data Access (query in `src/Buoc8a_xu_ly_dat.ipynb`); raw result `data/raw/soil_ssurgo_raw.csv`. The survey-area version was not recorded at download, so the retrieved values themselves are archived here |
| GFS 0.25° operational forecast grids | NSF NCAR GDEX dataset d084001 (ds084.1), accessed October 2026; request details in `src/Buoc7a_lay_du_lieu_GFS.ipynb` |

## Cleaning and excluded records

| Item | File |
|---|---|
| Every cleaning rule, with values before / removed / after per variable | `report/table_cleaning_log.csv` |
| Rain-gauge checks: flagged hours and rejected station-years | `report/table_prcp_station_year.csv` |
| Cleaned hourly data of the 22 stations | `data/processed/scan_clean.parquet` |

## GFS cycle and forecast-hour mapping

* Cycle: 00 UTC run of each day; only forecast steps are used, never the analysis (f000).
* 24-h forecast for issue day *d* at 06:00 local standard time: precipitation accumulated from forecast hour 12 to 36 of the 00 UTC run of day *d* (12 UTC day *d* to 12 UTC day *d*+1).
* 72-h forecast: forecast hours 12 to 84.
* Hour 12 = 06:00 CST. At the six Mountain Time stations (CO, NM) the window therefore starts one hour before the 06:00 MST issue time.
* Spatial features: nearest 0.25° cell (`gfs_prcp_24h`, `gfs_prcp_72h`) and mean / maximum over the surrounding 3 × 3 cells (`*_nbmean`, `*_nbmax`).
* Table of all station-day values: `data/processed/gfs_rain_forecast.csv`.

## Splits, buffers and calibration

| Item | File |
|---|---|
| Every sample (row_id, station, date, issue time, split, whether it is in the common 168-h rows) | `paper/extra_experiments/taimma_2027/outputs/split_manifest.csv` |
| Splits: train 2019-2022, model / feature selection 2023, test 2024, extra year 2025; issue dates after 28 December dropped in every year (no 72-h target crosses a split) | `data/processed/step4_handover.json` |
| Conformal calibration: quantile LightGBM trained on 2019-2022, scores on 2023, evaluated on 2024 and 2025 | `paper/extra_experiments/revision_2026_12/exp34.py`, `paper/extra_experiments/taimma_2027/exp_b_intervals.py` |

## Feature selection and models

| Item | File |
|---|---|
| Forward selection on 2023 (all rounds) | `report/table_s2_9_selection.csv`, final groups in `report/s2_final_features.json` |
| Forward selection repeated inside each leave-one-station-out fold | `paper/extra_experiments/nested_selection.csv`, `nested_rows.csv`, script `nested_loso.py` |
| LightGBM configuration | `report/params_best.json`, random search `report/table_tuning_summary.csv` |

## Predictions

| Item | File |
|---|---|
| Row-level predictions of the base, +GFS, oracle and final models, five seeds, 2024 and 2025 | `data/processed/pred_step9.parquet` |
| Station-level MAE and skill of these models | `paper/extra_experiments/taimma_2027/outputs/station_level_skill.csv` |
| LSTM predictions | `paper/extra_experiments/revision_2026_12/pred_lstm.parquet` |

## Analyses added for the TAIMMA 2027 revision

Scripts in `paper/extra_experiments/taimma_2027/`, run from the repository root as `python -I <script> . <output_dir>`:

* `exp_a_analysis.py`: paired MAE, per-station effects, station and calendar-week bootstrap of the skill gain and of the gap ratio, regional and seasonal results, GFS correlation shifted by one day, wetting-front effect by past rain, antecedent moisture and clay content, decision scores (POD, FAR, CSI with 95 % intervals; climatology and trend-rule baselines; alternative thresholds), worked example.
* `exp_b_intervals.py`: 10-90 % intervals and conformal calibration, coverage and width by station, season and rainfall.
* `exp_c_replay.py`: causal (past-only) replay of the issue-time inputs reconstructed from the cleaned data (`exact` and `conservative` modes).
* `raw_to_long.py` + `exp_c2_replay_raw.py`: the same replay using the original SCAN download (`data/raw/SCAN_hourly_2019-2025_wide_filled.csv`), which identifies interpolated hours, flagged gauge hours and flat lines exactly (`python -I exp_c2_replay_raw.py . <out> raw <raw22.parquet>`). This is the version reported in the paper.
* `exp_d_nested_tuning.py`: hyperparameter search repeated inside each leave-one-station-out fold.
* `exp_e_depths.py`: base, final and oracle models at 10 cm and 50 cm.
* `exp_f_gap_split.py`: remaining gap between the +GFS model and the oracle by rain occurrence, for rain thresholds of 1 to 10 mm.
* `fig_map.py`, `fig_decision.py`, `fig4_heldout.py`: Figures 1, 5 and 4 of the revised paper (`fig_map.py` needs the US state boundaries of the npm package `us-atlas`, converted to GeoJSON).

Outputs are in `paper/extra_experiments/taimma_2027/outputs/`.
