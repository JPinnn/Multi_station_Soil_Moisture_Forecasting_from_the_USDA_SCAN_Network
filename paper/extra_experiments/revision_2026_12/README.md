# Revision experiments (December 2026)

Extra experiments run for the revision of the ICIIT 2027 paper. Run every script from the repository root, e.g.
`python paper/extra_experiments/revision_2026_12/placebo5.py`. All scripts reuse `src/stage2.py` and the files in `data/processed/`.

| Script | What it does | Output |
|---|---|---|
| `placebo5.py` | Placebo with five uniform random constants per station (one per SSURGO property), 10 draws, test 2024 and LOSO | `placebo5_rows.csv` |
| `lstm.py` | LSTM baseline: 168 h of nine hourly SCAN variables at 3-h steps + the 16 base features, L1 loss, 3 seeds | `pred_lstm.parquet`, `lstm.log` |
| `exp34.py` | Final model with GFS shifted by one day (both directions), and conformalised quantile regression (CQR) calibrated on 2023 | `exp3_summary.csv`, `exp4_cqr.csv`, `exp34.log` |
| `figures/fig3.py`, `fig4.py`, `fig5.py` | Figures 4, 5 and 6 of the revised paper (rain response, soil placebo, decision CSI). The `_colv2` files are the official versions used in the paper | `figures/*.pdf` |

Station selection without the 2024 rule needs no script: every station excluded by the 2024 rule already has less than 70% valid 20-cm hours in 2019 to 2023 (`report/table_station_completeness.csv`), so the same 22 stations are selected.

Main results (skill relative to persistence, test year 2024):

- LSTM: 9.4% at 24 h and 11.1% at 72 h (LightGBM: 10.9% and 13.9%).
- Placebo of five constants: 11.4 to 11.8% at 24 h and 14.2 to 15.3% at 72 h (soil properties: 11.5% and 14.6%).
- GFS shifted by one day: 24-h skill 13.2% to 11.9%, correlation with gauge rain about 0.15.
- CQR coverage of the 10 to 90% interval: 82.0% (24 h) and 80.5% (72 h) in 2024, against 77.3% and 74.3% before calibration.
