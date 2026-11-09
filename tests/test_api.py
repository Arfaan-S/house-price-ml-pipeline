import json

import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import Ridge

from src.api import app
from src.config import TARGET
from src.pipeline import build_pipeline

VALID_INPUT = {
    "longitude": -122.23,
    "latitude": 37.88,
    "housing_median_age": 41,
    "total_rooms": 880,
    "total_bedrooms": 129,
    "population": 322,
    "households": 126,
    "median_income": 8.3252,
    "ocean_proximity": "NEAR BAY",
}


@pytest.fixture
def log_path(tmp_path, monkeypatch):
    path = tmp_path / "predictions.jsonl"
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(path))
    return path


@pytest.fixture
def client(tmp_path, monkeypatch, sample_df, log_path):
    """API client with a small model trained on synthetic data."""
    X, y = sample_df.drop(columns=[TARGET]), sample_df[TARGET]
    model_path = tmp_path / "model.joblib"
    joblib.dump(build_pipeline(Ridge()).fit(X, y), model_path)
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    with TestClient(app) as c:
        yield c


@pytest.fixture
def client_without_model(tmp_path, monkeypatch, log_path):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "does_not_exist.joblib"))
    with TestClient(app) as c:
        yield c


def test_health_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_valid_input(client):
    response = client.post("/predict", json=VALID_INPUT)
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["predicted_median_house_value"], float)
    assert body["model"] == "Ridge"


def test_predict_without_total_bedrooms(client):
    data = {k: v for k, v in VALID_INPUT.items() if k != "total_bedrooms"}
    assert client.post("/predict", json=data).status_code == 200


def test_predict_unknown_category_rejected(client):
    data = {**VALID_INPUT, "ocean_proximity": "MOON"}
    assert client.post("/predict", json=data).status_code == 422


def test_predict_out_of_range_longitude_rejected(client):
    data = {**VALID_INPUT, "longitude": 10.0}
    assert client.post("/predict", json=data).status_code == 422


def test_predict_zero_households_rejected(client):
    data = {**VALID_INPUT, "households": 0}
    assert client.post("/predict", json=data).status_code == 422


def test_predict_missing_required_field_rejected(client):
    data = {k: v for k, v in VALID_INPUT.items() if k != "median_income"}
    assert client.post("/predict", json=data).status_code == 422


def test_prediction_is_logged(client, log_path):
    client.post("/predict", json=VALID_INPUT)
    lines = log_path.read_text().strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["features"]["median_income"] == 8.3252
    assert "prediction" in record and "latency_ms" in record


def test_invalid_request_is_not_logged(client, log_path):
    client.post("/predict", json={**VALID_INPUT, "households": 0})
    assert not log_path.exists()


def test_health_and_predict_return_503_without_model(client_without_model):
    assert client_without_model.get("/health").status_code == 503
    assert client_without_model.post("/predict", json=VALID_INPUT).status_code == 503
