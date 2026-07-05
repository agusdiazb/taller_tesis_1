"""Encoding: numéricas + One-Hot de categóricas (ajuste solo en train)."""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from .features import get_modeling_column_lists


def _prepare_X_for_sklearn(X: pd.DataFrame) -> pd.DataFrame:
    """Convierte categorías (p. ej. lead_time_bin) a string para OneHotEncoder."""
    out = X.copy()
    cols = get_modeling_column_lists()
    for col in cols["categorical"]:
        out[col] = out[col].astype(str)
    return out


def build_preprocessor() -> ColumnTransformer:
    """
    Pipeline de columnas:
    - numéricas: passthrough (sin escalar; el escalado va en el pipeline del modelo LR en paso 3)
    - categóricas: One-Hot, ignore categorías no vistas en train
    """
    cols = get_modeling_column_lists()
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", cols["numeric"]),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cols["categorical"],
            ),
        ],
        verbose_feature_names_out=False,
    )


def fit_transform_train(
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
) -> tuple[ColumnTransformer, pd.DataFrame]:
    X_prep = _prepare_X_for_sklearn(X_train)
    X_enc = preprocessor.fit_transform(X_prep)
    names = preprocessor.get_feature_names_out()
    return preprocessor, pd.DataFrame(X_enc, columns=names, index=X_train.index)


def transform_test(
    preprocessor: ColumnTransformer,
    X_test: pd.DataFrame,
) -> pd.DataFrame:
    X_prep = _prepare_X_for_sklearn(X_test)
    X_enc = preprocessor.transform(X_prep)
    names = preprocessor.get_feature_names_out()
    return pd.DataFrame(X_enc, columns=names, index=X_test.index)


def save_preprocessor(preprocessor: ColumnTransformer, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, path)
