"""Central configuration: paths, column names and constants used across the project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "housing.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"

TARGET = "median_house_value"
CATEGORICAL_FEATURES = ["ocean_proximity"]
NUMERIC_FEATURES = [
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
]
# Ratio features created in src/features.py (see EDA section 8)
ENGINEERED_FEATURES = [
    "rooms_per_household",
    "bedrooms_per_room",
    "population_per_household",
]

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
TARGET_CAP = 500001  # house values are censored at this value (EDA section 3)

# --- Monitoring (see src/monitor.py) ---
LOG_PATH = ROOT / "logs" / "predictions.jsonl"
PSI_WARN = 0.1  # common rule of thumb: 0.1-0.25 = moderate shift
PSI_ALERT = 0.25  # >= 0.25 = significant shift
RMSE_ALERT_FACTOR = 1.25  # alert if live RMSE > 1.25 x test RMSE (own design choice)
