"""Preprocessing and model pipeline.

All preprocessing lives inside one scikit-learn Pipeline, so training and the later
API use exactly the same steps, and statistics (medians, scaling) are learned from
the training data only.
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES, ENGINEERED_FEATURES, NUMERIC_FEATURES
from src.features import RatioFeatures


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES + ENGINEERED_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def build_pipeline(estimator) -> Pipeline:
    """Full pipeline: ratio features -> imputation/scaling/encoding -> model."""
    return Pipeline(
        steps=[
            ("features", RatioFeatures()),
            ("preprocessor", build_preprocessor()),
            ("model", estimator),
        ]
    )
