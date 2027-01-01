# Paper material

- `extra_experiments/`: experiments reported in the paper in addition to the notebooks in `src/`.
  - `nested_loso.py`, `placebo10.py`: feature selection repeated inside each held-out-station fold, and a single-constant placebo.
  - `revision_2026_12/`: LSTM baseline, five-constant placebo, shifted GFS forecasts and conformal calibration.
  - `taimma_2027/`: causal replay of the inputs, nested tuning, forecasts at 10 and 50 cm, uncertainty, decision scores and interval coverage.
- `Multi_station_Soil_Moisture_Forecasting_ICIIT2027.pdf` and `latex/`: an earlier draft. It differs from the accepted paper in text, results and author list.

The other numbers in the paper come from the tables in `report/`.
