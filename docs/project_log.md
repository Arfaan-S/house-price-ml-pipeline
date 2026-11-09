# Project Log – End-to-End ML Pipeline Deployment (Task 1.1)

Course: CSEBDSMTP01-01 · Deadline: 18 November 2026
Repository: https://github.com/Arfaan-S/house-price-ml-pipeline (private)

---

## 9 November 2026

### 1. Planning and requirements
- Read the task sheet, project report guidelines, formatting guidelines, plagiarism guideline and AI-use guideline.
- Task aspects to cover: data collection/preprocessing, feature engineering and model development, model evaluation, deployment, monitoring and evaluation of model performance.
- Report: 7–10 pages of text (Bachelor), third person, APA 7, affidavit via myCampus.
- AI-use rules adopted: keep an AI log (`docs/ai_log.md`), verify all AI output, be able to explain every part, no personal data in AI tools, repository stays private (IU holds the copyright of the task).
- Schedule: monitoring by 14 Nov, report writing 15–16 Nov, final checks 17 Nov, submission 18 Nov.

### 2. Dataset
- Chosen: California Housing (1990 census block groups), target `median_house_value`, regression.
- Verified that the CSV is identical in content to the Kaggle dataset `camnugent/california-housing-prices` (also used in Géron, 2019).
- 20,640 rows, 9 input features (8 numeric, 1 categorical `ocean_proximity`), `total_bedrooms` has missing values, target is capped at 500,001.

### 3. Environment and repository
- Private GitHub repo `house-price-ml-pipeline` (private because the task material is copyrighted by IU).
- Development on macOS in VS Code with a Python 3.12 virtual environment (`.venv`) instead of Google Colab, for reproducibility, testing and Docker support.
- Problems and fixes: a second `.venv` outside the repo (deleted; repo folder opened as workspace root); double `((.venv))` prompt (harmless double activation).
- `.gitignore`: `.venv/`, `__pycache__/`, `.DS_Store`, `models/*.joblib`, `.ipynb_checkpoints/`, `.pytest_cache/`, `.env`, `*.pyc`, `logs/`.
- Dependencies split: `requirements-api.txt` (runtime, used by Docker) and `requirements.txt` (adds notebooks, pytest, httpx).

### 4. Exploratory data analysis (`notebooks/01_eda.ipynb`)
- Checked distributions, missing values, outliers, capped target values, correlations and geographic patterns.
- Main findings: `median_income` is the strongest predictor; 207 missing values in `total_bedrooms`; target censored at 500,001; strong regional price differences; `ISLAND` has only 5 rows (stratifying on `ocean_proximity` not possible).
- Decisions: median imputation, ratio features, one-hot encoding with `handle_unknown="ignore"`, split stratified on income categories.

### 5. Pipeline and training (`src/`)
- `config.py` (paths and constants), `data.py` (loading, stratified 80/20 split, `random_state=42`), `features.py` (`RatioFeatures`: rooms per household, bedrooms per room, population per household; zero denominators become NaN), `pipeline.py` (feature step → ColumnTransformer → model), `train.py`.
- Preprocessing inside one scikit-learn `Pipeline`, so training and serving use the same steps and no test information leaks into preprocessing.
- Models compared with 5-fold cross-validation on the training set (16,512 rows):

| Model | CV RMSE (USD) | CV R² |
|---|---|---|
| Baseline (median) | 118,937 | −0.057 |
| Ridge | 68,433 | 0.650 |
| Random forest (200 trees) | 50,452 | 0.810 |
| HistGradientBoosting | 46,895 | 0.836 |

- Best model by CV: HistGradientBoosting. Test set used once (4,128 rows): RMSE 45,031.5 USD, MAE 30,584 USD, R² 0.844; RMSE excluding capped rows 42,296 USD.
- Results saved to `reports/metrics.json`, model to `models/model.joblib` (not committed).

### 6. Evaluation (`notebooks/02_evaluation.ipynb`)
- Permutation importance, residual analysis, bias by price range, by region and for capped rows.
- Figures saved in `docs/figures/`.
- Issue: first execution with a non-interactive plotting backend embedded no figures; re-executed normally, 5 figures embedded.
- Fixed a misleading label in the price-range table ("500k+ (capped)" → "500k+", because the bin also contains rows at exactly 500,000).

### 7. API (`src/api.py`)
- FastAPI with Pydantic validation (ranges for all fields, `ocean_proximity` restricted to the 5 known categories, `total_bedrooms` optional).
- Endpoints: `GET /health` (503 if the model is not loaded) and `POST /predict`.
- Every valid prediction is appended to `logs/predictions.jsonl` (timestamp, model, prediction, latency, input features). A logging error never breaks a prediction.
- Configurable via `MODEL_PATH` and `PREDICTION_LOG_PATH`.
- Tested manually in the interactive docs (`/docs`): valid request returned a prediction (dataset row 1 → 450,039.59; this row is probably in the training data, so it is not evidence of accuracy); invalid request returned HTTP 422.
- Screenshots saved in `docs/screenshots/` and uploaded to GitHub.

### 8. Tests
- `pytest.ini` with `pythonpath = .`; `tests/conftest.py` with a synthetic dataset fixture.
- `tests/test_pipeline.py` (7 tests): ratio features, zero denominators, no input mutation, missing values, unseen category, expected columns, reproducible and disjoint split.
- `tests/test_api.py` (10 tests): health, valid prediction, optional field, 422 cases, logging, no logging for invalid requests, 503 without model.
- `tests/test_monitor.py` (7 tests): PSI behaviour, drift flags, performance alert threshold, log loading.
- Result: 24 passed. One harmless deprecation warning (Starlette/httpx test client).

### 9. Docker and CI
- `Dockerfile`: `python:3.12-slim`, installs `requirements-api.txt`, trains the model during `docker build` from the committed `data/raw/housing.csv` (the model file itself is gitignored), non-root user, health check, `uvicorn` on port 8000.
- `.dockerignore`, `scripts/smoke_test.sh` (waits for `/health`, valid request, expects 422 for an invalid request).
- `.github/workflows/ci.yml`: job `test` (pytest) and job `docker` (build, run, smoke test).
- First attempt of `docker build` failed with "failed to connect to the docker API": Docker Desktop was not running. Started Docker Desktop, waited for "Engine running", build succeeded.
- Local result: container built and ran; smoke test passed (prediction 450,039.59, invalid request 422), identical to the local run outside Docker.
- Pushed to GitHub. GitHub Actions result: **[to confirm: both jobs green – add screenshot]**.

### 10. Monitoring (`src/monitor.py`, `src/simulate.py`, `scripts/plot_monitoring.py`)
- Three monitoring areas: service (volume, latency, prediction distribution), data drift (PSI with decile bins from the training inputs, plus KS statistic; categorical features via PSI on category shares), model performance (RMSE, MAE, R², bias once true values are available).
- Thresholds (own design decisions, documented in `src/config.py`): PSI < 0.1 ok, 0.1–0.25 warning, ≥ 0.25 alert; performance alert if live RMSE > 1.25 × test RMSE.
- No real users exist, so production traffic is simulated from the held-out test set (800 requests per scenario) in three scenarios:
  - `normal`: random test rows
  - `covariate_shift`: only high-income coastal areas send requests (real rows, true relationship unchanged)
  - `price_shock`: normal inputs, true prices 25 % higher
- Results (reproduced on my own machine, same numbers as the original run):

| Scenario | Drift status | Live RMSE (USD) | RMSE / test RMSE | Performance status |
|---|---|---|---|---|
| Normal | ok (all PSI < 0.02) | 43,946 | 0.98 | ok |
| Covariate shift | ALERT (longitude 0.28, latitude 0.51, median_income 4.44, ocean_proximity 2.70) | 50,742 | 1.13 | ok |
| Price shock | ok | 80,292 | 1.78 | ALERT (bias −51,814 USD) |

- Interpretation: drift detection alone misses a change in the market (price shock); performance monitoring needs true values, which usually arrive late. A large input shift does not automatically mean a large increase in error (covariate shift).
- Figures: `docs/figures/monitoring_drift_psi.png`, `docs/figures/monitoring_rmse.png`; reports in `reports/monitoring_*.json`; screenshot `docs/screenshots/monitoring_price_shock.png`.
- Limitation: the scenarios are simulated; real drift would be less clean-cut, and the thresholds are rules of thumb that were not tuned on real incidents.

### 11. AI use today
- Claude was used for planning, code generation, explanations and checking of requirements (details in `docs/ai_log.md`).
- Own verification: ran all tests locally, re-ran training and monitoring on my machine and compared the numbers, ran the Docker build and smoke test myself, checked the screenshots and figures.

---

## Open items

- [ ] Confirm GitHub Actions is green (both jobs) and save a screenshot
- [ ] Save the monitoring screenshot(s) in `docs/screenshots/` and push
- [ ] Update `docs/ai_log.md` for today (Docker/CI, monitoring)
- [ ] Optional: hyperparameter tuning of HistGradientBoosting
- [ ] Write the report (structure → introduction and main body → conclusion, appendix, references)
- [ ] Apply the formatting guidelines (Arial/Calibri 11 pt, 1.5 spacing, 2 cm margins, page numbering, lists of figures/tables/abbreviations/appendices)
- [ ] APA 7 reference list; plagiarism check; AI-guideline checklist
- [ ] Affidavit via myCampus; submit by 18 November 2026

## Planned schedule

| Date | Work |
|---|---|
| Tue 10 Nov | CI confirmed, logs updated, report structure and introduction |
| Sat 14 Nov | Optional tuning, all figures and screenshots final |
| Sun 15 Nov | Main body of the report |
| Mon 16 Nov | Conclusion, appendix, formatting, references |
| Tue 17 Nov | Final checks, plagiarism check, affidavit |
| Wed 18 Nov | Submission |
