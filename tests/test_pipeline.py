import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from src.config import ENGINEERED_FEATURES, NUMERIC_FEATURES, TARGET
from src.data import make_splits
from src.features import RatioFeatures
from src.pipeline import build_pipeline


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Small synthetic dataset with the same columns as the real data."""
    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame(
        {
            "longitude": rng.uniform(-124, -114, n),
            "latitude": rng.uniform(32, 42, n),
            "housing_median_age": rng.integers(1, 53, n).astype(float),
            "total_rooms": rng.integers(100, 5000, n).astype(float),
            "total_bedrooms": rng.integers(20, 1000, n).astype(float),
            "population": rng.integers(50, 3000, n).astype(float),
            "households": rng.integers(10, 900, n).astype(float),
            "median_income": rng.uniform(0.5, 12, n),
            "ocean_proximity": rng.choice(
                ["<1H OCEAN", "INLAND", "NEAR OCEAN", "NEAR BAY"], n
            ),
        }
    )
    df[TARGET] = 50_000 + 40_000 * df["median_income"] + rng.normal(0, 10_000, n)
    df.loc[:9, "total_bedrooms"] = np.nan  # simulate missing values
    return df


def test_ratio_features_values(sample_df):
    out = RatioFeatures().transform(sample_df)
    expected = sample_df["total_rooms"] / sample_df["households"]
    assert np.allclose(out["rooms_per_household"], expected)
    assert set(ENGINEERED_FEATURES).issubset(out.columns)


def test_ratio_features_zero_denominator_gives_nan(sample_df):
    sample_df.loc[0, "households"] = 0
    out = RatioFeatures().transform(sample_df)
    assert np.isnan(out.loc[0, "rooms_per_household"])
    assert not np.isinf(out["rooms_per_household"]).any()


def test_ratio_features_does_not_modify_input(sample_df):
    before = sample_df.copy()
    RatioFeatures().transform(sample_df)
    pd.testing.assert_frame_equal(sample_df, before)


def test_pipeline_handles_missing_values(sample_df):
    X, y = sample_df.drop(columns=[TARGET]), sample_df[TARGET]
    pipe = build_pipeline(Ridge()).fit(X, y)
    pred = pipe.predict(X)
    assert pred.shape == (len(X),)
    assert not np.isnan(pred).any()


def test_pipeline_ignores_unseen_category(sample_df):
    X, y = sample_df.drop(columns=[TARGET]), sample_df[TARGET]
    pipe = build_pipeline(Ridge()).fit(X, y)
    new = X.iloc[:3].copy()
    new["ocean_proximity"] = "ISLAND"  # not present in training data
    assert not np.isnan(pipe.predict(new)).any()


def test_pipeline_expected_input_columns(sample_df):
    X = sample_df.drop(columns=[TARGET])
    assert set(NUMERIC_FEATURES + ["ocean_proximity"]) == set(X.columns)


def test_split_is_reproducible_and_disjoint(sample_df):
    a = make_splits(sample_df)
    b = make_splits(sample_df)
    pd.testing.assert_index_equal(a[0].index, b[0].index)
    assert set(a[0].index).isdisjoint(set(a[1].index))
    assert len(a[0]) + len(a[1]) == len(sample_df)
    assert TARGET not in a[0].columns
