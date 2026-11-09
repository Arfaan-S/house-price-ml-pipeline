"""Train and compare models, evaluate the best one once on the test set, save it.

Run from the repository root:
    python -m src.train
"""
import json
import time

import joblib
import numpy as np
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import cross_validate

from src.config import (
    CV_FOLDS,
    METRICS_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    TARGET_CAP,
)
from src.data import load_data, make_splits
from src.pipeline import build_pipeline


def candidate_models() -> dict:
    return {
        "baseline_median": DummyRegressor(strategy="median"),
        "ridge": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(
            n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE
        ),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            random_state=RANDOM_STATE
        ),
    }


def evaluate(model, X, y) -> dict:
    """Metrics on all rows and on rows below the censoring cap."""
    pred = model.predict(X)
    below_cap = (y < TARGET_CAP).to_numpy()
    return {
        "rmse": float(root_mean_squared_error(y, pred)),
        "mae": float(mean_absolute_error(y, pred)),
        "r2": float(r2_score(y, pred)),
        "rmse_excluding_capped": float(
            root_mean_squared_error(y[below_cap], pred[below_cap])
        ),
        "n_rows": int(len(y)),
    }


def main() -> dict:
    df = load_data()
    X_train, X_test, y_train, y_test = make_splits(df)
    print(f"Train rows: {len(X_train)} | Test rows: {len(X_test)}")

    # 1) Compare models with cross-validation on the training data only
    cv_results = {}
    for name, estimator in candidate_models().items():
        start = time.time()
        scores = cross_validate(
            build_pipeline(estimator),
            X_train,
            y_train,
            cv=CV_FOLDS,
            scoring=("neg_root_mean_squared_error", "neg_mean_absolute_error", "r2"),
        )
        cv_results[name] = {
            "rmse_mean": float(-scores["test_neg_root_mean_squared_error"].mean()),
            "rmse_std": float(scores["test_neg_root_mean_squared_error"].std()),
            "mae_mean": float(-scores["test_neg_mean_absolute_error"].mean()),
            "r2_mean": float(scores["test_r2"].mean()),
            "seconds": round(time.time() - start, 1),
        }
        r = cv_results[name]
        print(
            f"{name:<24} CV RMSE {r['rmse_mean']:>10,.0f} (+/- {r['rmse_std']:,.0f}) "
            f"| MAE {r['mae_mean']:>9,.0f} | R2 {r['r2_mean']:.3f}"
        )

    # 2) Pick the best model by CV RMSE, refit on all training data
    best_name = min(cv_results, key=lambda n: cv_results[n]["rmse_mean"])
    best_model = build_pipeline(candidate_models()[best_name]).fit(X_train, y_train)

    # 3) Evaluate once on the held-out test set (baseline for comparison)
    baseline = build_pipeline(candidate_models()["baseline_median"]).fit(
        X_train, y_train
    )
    test_results = {
        "best_model": best_name,
        "best": evaluate(best_model, X_test, y_test),
        "baseline_median": evaluate(baseline, X_test, y_test),
    }
    print(f"\nBest model (by CV): {best_name}")
    print("Test set:", json.dumps(test_results["best"], indent=2))

    # 4) Save the model and the metrics
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    report = {
        "dataset_rows": int(len(df)),
        "random_state": RANDOM_STATE,
        "cv_folds": CV_FOLDS,
        "cross_validation": cv_results,
        "test": test_results,
        "versions": {"scikit-learn": sklearn.__version__, "numpy": np.__version__},
    }
    METRICS_PATH.write_text(json.dumps(report, indent=2))
    print(f"\nSaved model to {MODEL_PATH} and metrics to {METRICS_PATH}")
    return report


if __name__ == "__main__":
    main()
