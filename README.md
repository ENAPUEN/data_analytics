# Retail Demand Forecasting

This repository contains a lightweight, end-to-end demand forecasting workflow. A small synthetic dataset is provided in `data/sample_demand.csv`, along with a reproducible pipeline that engineers lagged features, trains a Random Forest model, and exports evaluation artifacts.

## Project structure

- `data/sample_demand.csv` – sample daily sales time series used for quick experimentation.
- `src/forecasting/` – modular Python package implementing data loading, feature engineering, model training, and the CLI pipeline.
- `artifacts/` – default location for generated metrics and forecast outputs.
- `requirements.txt` – minimal dependencies for running the pipeline.

## Quickstart

1. Install dependencies (Python 3.10+ recommended):

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Run the pipeline (uses the bundled sample data by default):

   ```bash
   python -m forecasting.pipeline --artifacts artifacts --test-days 14
   ```

   The command prints key metrics and writes:

   - `artifacts/metrics.json` with RMSE/MAE/MAPE
   - `artifacts/forecast.csv` with actual vs. predicted values

3. Swap in your own data by providing a CSV with `date` and `sales` columns:

   ```bash
   python -m forecasting.pipeline --data /path/to/your_demand.csv --artifacts outputs
   ```

## Notes

- Feature generation happens before the temporal split to ensure lagged values are available to the test set without leakage.
- The model uses sensible defaults (300 trees, depth 8). Tune hyperparameters in `src/forecasting/modeling.py` for more complex datasets.
