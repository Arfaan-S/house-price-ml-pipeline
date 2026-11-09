import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.config import ENGINEERED_FEATURES, NUMERIC_FEATURES, TARGET
from src.data import make_splits
from src.features import RatioFeatures
from src.pipeline import build_pipeline

# The sample_df fixture (synthetic data) lives in tests/conftest.py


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
