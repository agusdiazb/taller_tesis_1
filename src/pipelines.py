"""Construcción de pipelines sklearn para cada modelo."""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import BASE_CATEGORICAL, BASE_NUMERIC, ENGINEERED_CATEGORICAL, ENGINEERED_NUMERIC


def _get_feature_lists() -> tuple[list[str], list[str]]:
    numeric = BASE_NUMERIC + ENGINEERED_NUMERIC
    categorical = BASE_CATEGORICAL + ENGINEERED_CATEGORICAL
    return numeric, categorical


def build_lr_pipeline(
    C: float = 1.0,
    max_iter: int = 2000,
    penalty: str = "l2",
    class_weight=None,
) -> Pipeline:
    """
    Regresión Logística L2 con escalado de numéricas.
    LR necesita StandardScaler porque es sensible a la escala
    (lead_time puede ir de 0 a 443; has_history de 0 a 1).
    """
    numeric_cols, categorical_cols = _get_feature_lists()
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([
        ("prep", preprocessor),
        (
            "model",
            LogisticRegression(
                C=C,
                penalty=penalty,
                solver="liblinear",  # admite l1/l2 y es estable en este caso
                max_iter=max_iter,
                class_weight=class_weight,
                random_state=42,
            ),
        ),
    ])


def build_rf_pipeline(n_estimators: int = 200, max_depth: int | None = None,
                      min_samples_leaf: int = 1, min_samples_split: int = 2,
                      max_features: str = "sqrt", class_weight=None) -> Pipeline:
    """
    Random Forest — no necesita escalado (árboles son invariantes a la escala).
    """
    from sklearn.ensemble import RandomForestClassifier
    numeric_cols, categorical_cols = _get_feature_lists()
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([
        ("prep", preprocessor),
        ("model", RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            min_samples_split=min_samples_split,
            max_features=max_features,
            class_weight=class_weight,
            n_jobs=-1,
            random_state=42,
        )),
    ])


def build_xgb_pipeline(learning_rate: float = 0.1, max_depth: int = 6,
                        n_estimators: int = 300, subsample: float = 0.8,
                        colsample_bytree: float = 0.8,
                        scale_pos_weight: float = 1.0,
                        min_child_weight: float = 1.0,
                        gamma: float = 0.0) -> Pipeline:
    """
    XGBoost — no necesita escalado.
    """
    from xgboost import XGBClassifier
    numeric_cols, categorical_cols = _get_feature_lists()
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([
        ("prep", preprocessor),
        ("model", XGBClassifier(
            learning_rate=learning_rate,
            max_depth=max_depth,
            n_estimators=n_estimators,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            scale_pos_weight=scale_pos_weight,
            min_child_weight=min_child_weight,
            gamma=gamma,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )),
    ])
