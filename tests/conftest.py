import numpy as np
import pandas as pd
import pytest

from src.config import TARGET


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
