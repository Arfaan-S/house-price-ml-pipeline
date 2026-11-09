"""Monitoring of the deployed model.

Three things are monitored:
1. Service: request volume, latency and the distribution of predictions (from the log).
2. Data drift: do the incoming requests still look like the training data?
3. Model performance: how large is the error once true values become known?
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.config import (
    CATEGORICAL_FEATURES,
    LOG_PATH,
    METRICS_PATH,
    NUMERIC_FEATURES,
    PSI_ALERT,
    PSI_WARN,
    RMSE_ALERT_FACTOR,
)
from src.data import load_data, make_splits

EPS = 1e-4  # avoids log(0) for empty bins


def load_log(path=LOG_PATH) -> pd.DataFrame:
    """Read the JSONL prediction log into a flat DataFrame."""
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    if not records:
        raise ValueError(f"No predictions found in {path}")
    df = pd.json_normalize(records)
    df.columns = [c.replace("features.", "") for c in df.columns]
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def _psi_from_shares(ref: np.ndarray, cur: np.ndarray) -> float:
    ref = np.clip(ref, EPS, None)
    cur = np.clip(cur, EPS, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def psi_numeric(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Population Stability Index with bins taken from reference quantiles."""
    reference, current = reference.dropna(), current.dropna()
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.histogram(reference, edges)[0] / len(reference)
    cur_share = np.histogram(current, edges)[0] / len(current)
    return _psi_from_shares(ref_share, cur_share)


def psi_categorical(reference: pd.Series, current: pd.Series) -> float:
    """PSI over category shares (categories unseen in training count as their own)."""
    cats = sorted(set(reference.dropna()) | set(current.dropna()))
    ref_share = reference.value_counts(normalize=True).reindex(cats, fill_value=0)
    cur_share = current.value_counts(normalize=True).reindex(cats, fill_value=0)
    return _psi_from_shares(ref_share.to_numpy(), cur_share.to_numpy())


def status_from_psi(psi: float) -> str:
    if psi >= PSI_ALERT:
        return "ALERT"
    if psi >= PSI_WARN:
        return "warning"
    return "ok"


def drift_report(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    """Compare every input feature of the live requests with the training data."""
    rows = []
    for col in NUMERIC_FEATURES:
        psi = psi_numeric(reference[col], current[col])
        ks = ks_2samp(reference[col].dropna(), current[col].dropna())
        rows.append((col, psi, ks.statistic, status_from_psi(psi)))
    for col in CATEGORICAL_FEATURES:
        psi = psi_categorical(reference[col], current[col])
        rows.append((col, psi, np.nan, status_from_psi(psi)))
    return pd.DataFrame(rows, columns=["feature", "psi", "ks_statistic", "status"])


def service_summary(log: pd.DataFrame) -> dict:
    """Volume, latency and prediction distribution."""
    return {
        "n_requests": int(len(log)),
        "first_request": log["timestamp"].min().isoformat(),
        "last_request": log["timestamp"].max().isoformat(),
        "latency_ms_mean": round(float(log["latency_ms"].mean()), 2),
        "latency_ms_p95": round(float(log["latency_ms"].quantile(0.95)), 2),
        "prediction_mean": round(float(log["prediction"].mean()), 2),
        "prediction_median": round(float(log["prediction"].median()), 2),
    }


def performance_report(predictions, truth, reference_rmse: float) -> dict:
    """Error metrics on requests whose true value is known, with an alert flag."""
    rmse = root_mean_squared_error(truth, predictions)
    return {
        "n_labelled": int(len(truth)),
        "rmse": round(float(rmse), 1),
        "mae": round(float(mean_absolute_error(truth, predictions)), 1),
        "r2": round(float(r2_score(truth, predictions)), 3),
        "mean_error_bias": round(float(np.mean(np.asarray(predictions) - np.asarray(truth))), 1),
        "reference_rmse": round(float(reference_rmse), 1),
        "rmse_ratio": round(float(rmse / reference_rmse), 2),
        "status": "ALERT" if rmse > RMSE_ALERT_FACTOR * reference_rmse else "ok",
    }


def reference_rmse() -> float:
    """Test-set RMSE measured at training time (the expected error level)."""
    with open(METRICS_PATH, encoding="utf-8") as f:
        return json.load(f)["test"]["best"]["rmse"]


def training_reference() -> pd.DataFrame:
    """Inputs of the training set: the 'normal' data the model has seen."""
    X_train, _, _, _ = make_splits(load_data())
    return X_train


def monitor(log_path, labels_path=None) -> dict:
    """Run all checks on a prediction log and return one report dictionary."""
    log = load_log(log_path)
    report = {"service": service_summary(log)}
    drift = drift_report(training_reference(), log)
    report["drift"] = drift.round(4).to_dict(orient="records")
    report["drift_status"] = (
        "ALERT" if (drift["status"] == "ALERT").any()
        else "warning" if (drift["status"] == "warning").any() else "ok"
    )
    if labels_path:
        truth = pd.read_csv(labels_path)["true_value"].to_numpy()
        n = min(len(truth), len(log))  # labels arrive in request order
        report["performance"] = performance_report(
            log["prediction"].to_numpy()[:n], truth[:n], reference_rmse()
        )
    return report


def main():
    parser = argparse.ArgumentParser(description="Monitor a prediction log.")
    parser.add_argument("--log", default=str(LOG_PATH))
    parser.add_argument("--labels", help="CSV with a true_value column, in request order")
    parser.add_argument("--out", help="write the report as JSON")
    args = parser.parse_args()

    report = monitor(args.log, args.labels)
    print(json.dumps(report["service"], indent=2))
    print("\nDrift (PSI < 0.1 ok, 0.1-0.25 warning, >= 0.25 alert):")
    print(pd.DataFrame(report["drift"]).to_string(index=False))
    print("Overall drift status:", report["drift_status"])
    if "performance" in report:
        print("\nPerformance:", json.dumps(report["performance"], indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
