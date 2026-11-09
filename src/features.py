"""Custom feature engineering step (ratio features, see EDA section 8)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Divide two columns; a zero denominator gives NaN instead of infinity."""
    return numerator / denominator.replace(0, np.nan)


class RatioFeatures(BaseEstimator, TransformerMixin):
    """Add rooms_per_household, bedrooms_per_room and population_per_household.

    The transformer has no parameters to learn, so it cannot leak information from
    the test data. Missing inputs (for example total_bedrooms) stay NaN and are
    imputed later in the pipeline.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["rooms_per_household"] = _safe_divide(X["total_rooms"], X["households"])
        X["bedrooms_per_room"] = _safe_divide(X["total_bedrooms"], X["total_rooms"])
        X["population_per_household"] = _safe_divide(X["population"], X["households"])
        return X
