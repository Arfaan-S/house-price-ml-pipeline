# House Price ML Pipeline

End-to-end machine learning system (IU course project, Task 1.1): predicts the
median house value of California census block groups, served through a REST API.

## Structure
- `src/` – configuration, data loading, feature engineering, pipeline, training, API
- `notebooks/` – EDA and model evaluation
- `tests/` – pytest tests for pipeline and API
- `reports/metrics.json` – cross-validation and test results
- `docs/` – project log, AI-use log, figures, screenshots
- `Dockerfile`, `.github/workflows/ci.yml`, `scripts/smoke_test.sh` – deployment and CI

## Setup (macOS)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Train, test, run
```bash
python -m src.train                  # writes models/model.joblib and reports/metrics.json
pytest                               # run tests
uvicorn src.api:app --reload         # API at http://127.0.0.1:8000, docs at /docs
```

## Docker
```bash
docker build -t house-price-api .    # trains the model during the build
docker run -p 8000:8000 house-price-api
./scripts/smoke_test.sh              # in a second terminal
```

## Monitoring
Every valid prediction is appended to `logs/predictions.jsonl` (inputs, prediction,
latency, timestamp). Set `PREDICTION_LOG_PATH` to change the location.

```bash
python -m src.monitor --log logs/predictions.jsonl     # service stats + drift check
# Demo with simulated traffic (normal, covariate_shift, price_shock):
python -m src.simulate normal
python -m src.monitor --log logs/sim_normal.jsonl --labels logs/sim_normal_labels.csv \
    --out reports/monitoring_normal.json
python scripts/plot_monitoring.py                       # figures for the report
```
Drift is measured with the Population Stability Index (PSI < 0.1 ok, 0.1-0.25 warning,
>= 0.25 alert). Performance alerts when the live RMSE exceeds 1.25 x the test RMSE.

## Data
California Housing (1990 census), as used in Géron (2019); same data as the Kaggle
dataset `camnugent/california-housing-prices`.
