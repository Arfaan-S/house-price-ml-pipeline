"""Loading the raw data and creating a reproducible train/test split."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATA_PATH, RANDOM_STATE, TARGET, TEST_SIZE


def load_data(path=DATA_PATH) -> pd.DataFrame:
    """Read the raw CSV file."""
    return pd.read_csv(path)


def make_splits(df: pd.DataFrame):
    """Split into train and test sets.

    The split is stratified on income categories, because median_income is the
    strongest predictor (EDA section 6). This keeps the income distribution of the
    train and test sets similar. Stratifying on ocean_proximity is not possible
    because the ISLAND category has only 5 rows.
    """
    income_category = pd.cut(
        df["median_income"],
        bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf],
        labels=[1, 2, 3, 4, 5],
    )
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=income_category,
    )
