import json

import numpy as np
import pandas as pd
import pytest

from src.config import RMSE_ALERT_FACTOR
from src.monitor import (
    drift_report,
    load_log,
    performance_report,
    psi_categorical,
    psi_numeric,
    service_summary,
)


def test_psi_of_identical_distributions_is_near_zero():
    x = pd.Series(np.random.default_rng(0).normal(size=5000))
    assert psi_numeric(x, x) == pytest.approx(0.0, abs=1e-6)


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(0, 1, 5000))
    cur = pd.Series(rng.normal(2, 1, 5000))
    assert psi_numeric(ref, cur) > 0.25


def test_psi_categorical_new_category_counts():
    ref = pd.Series(["A"] * 90 + ["B"] * 10)
    cur = pd.Series(["A"] * 50 + ["C"] * 50)
    assert psi_categorical(ref, cur) > 0.25


def test_drift_report_flags_only_shifted_feature(sample_df):
    current = sample_df.copy()
    current["median_income"] = current["median_income"] + 10
    report = drift_report(sample_df, current).set_index("feature")
    assert report.loc["median_income", "status"] == "ALERT"
    assert report.loc["longitude", "status"] == "ok"


def test_performance_alert_threshold():
    truth = np.full(100, 100_000.0)
    ok = performance_report(truth + 1_000, truth, reference_rmse=2_000)
    bad = performance_report(truth + 2_000 * RMSE_ALERT_FACTOR * 2, truth, reference_rmse=2_000)
    assert ok["status"] == "ok"
    assert bad["status"] == "ALERT"


def test_load_log_and_service_summary(tmp_path):
    path = tmp_path / "log.jsonl"
    records = [
        {
            "timestamp": f"2026-01-01T00:0{i}:00+00:00",
            "model": "Ridge",
            "prediction": 100.0 + i,
            "latency_ms": 5.0 + i,
            "features": {"median_income": 3.0 + i, "ocean_proximity": "INLAND"},
        }
        for i in range(3)
    ]
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    log = load_log(path)
    assert {"median_income", "ocean_proximity", "prediction"} <= set(log.columns)
    summary = service_summary(log)
    assert summary["n_requests"] == 3
    assert summary["prediction_mean"] == 101.0


def test_load_log_empty_file_raises(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    with pytest.raises(ValueError):
        load_log(path)
