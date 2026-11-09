"""Simulate production traffic for the monitoring demo.

No real users exist for this project, so new data is simulated from the held-out
test set (rows the model never saw during training). Three scenarios:

- normal:          a random sample of the test set (nothing changes)
- covariate_shift: only high-income coastal areas send requests (inputs change,
                   the relationship between inputs and price stays the same)
- price_shock:     same inputs as normal, but true prices are 25 % higher
                   (the market changes; inputs look normal, the model gets worse)

Output per scenario: a prediction log in the same format as the API writes, and a
CSV with the true values in request order (they arrive later in real life).
"""
import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from src.config import MODEL_PATH, RANDOM_STATE, ROOT
from src.data import load_data, make_splits

SCENARIOS = ("normal", "covariate_shift", "price_shock")


def _draw_requests(scenario: str, n: int):
    _, X_test, _, y_test = make_splits(load_data())
    rng = np.random.default_rng(RANDOM_STATE)
    if scenario == "covariate_shift":
        coastal = X_test["ocean_proximity"].isin(["NEAR BAY", "NEAR OCEAN", "<1H OCEAN"])
        rich = X_test["median_income"] > X_test["median_income"].quantile(0.6)
        pool = X_test.index[coastal & rich]
    else:
        pool = X_test.index
    chosen = rng.choice(pool, size=min(n, len(pool)), replace=False)
    X, y = X_test.loc[chosen], y_test.loc[chosen].copy()
    if scenario == "price_shock":
        y = y * 1.25
    return X, y


def simulate(scenario: str, n: int = 800, out_dir=ROOT / "logs") -> tuple[Path, Path]:
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario!r}; choose from {SCENARIOS}")
    model = joblib.load(MODEL_PATH)
    model_name = type(model.named_steps["model"]).__name__
    X, y = _draw_requests(scenario, n)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"sim_{scenario}.jsonl"
    labels_path = out_dir / f"sim_{scenario}_labels.csv"

    start = datetime.now(timezone.utc) - timedelta(minutes=len(X))
    with log_path.open("w", encoding="utf-8") as f:
        for i, (_, row) in enumerate(X.iterrows()):
            features = {k: (None if pd.isna(v) else v) for k, v in row.to_dict().items()}
            features = {k: (v.item() if hasattr(v, "item") else v) for k, v in features.items()}
            t0 = perf_counter()
            pred = float(model.predict(row.to_frame().T.infer_objects())[0])
            latency = (perf_counter() - t0) * 1000
            record = {
                "timestamp": (start + timedelta(minutes=i)).isoformat(),
                "model": model_name,
                "prediction": pred,
                "latency_ms": round(latency, 2),
                "features": features,
            }
            f.write(json.dumps(record) + "\n")
    pd.DataFrame({"true_value": y.to_numpy()}).to_csv(labels_path, index=False)
    return log_path, labels_path


def main():
    parser = argparse.ArgumentParser(description="Simulate production traffic.")
    parser.add_argument("scenario", choices=SCENARIOS)
    parser.add_argument("-n", type=int, default=800)
    args = parser.parse_args()
    log_path, labels_path = simulate(args.scenario, args.n)
    print(f"Wrote {log_path} and {labels_path}")


if __name__ == "__main__":
    main()
