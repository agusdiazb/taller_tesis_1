"""Partición train/test estratificada."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import RANDOM_STATE, TEST_SIZE
from .features import get_modeling_column_lists


def load_fe_dataset(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def get_modeling_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Devuelve X (solo columnas de modelado) e y.

    Incluye numéricas + categóricas definidas en features.py.
    """
    cols = get_modeling_column_lists()
    feature_cols = cols["numeric"] + cols["categorical"]
    X = df[feature_cols].copy()
    y = df["y"].astype(int)
    return X, y


def stratified_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """70/30 estratificado por la clase y."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def class_balance_report(y: pd.Series, label: str) -> dict:
    n = len(y)
    n_pos = int((y == 1).sum())
    return {
        "conjunto": label,
        "n": n,
        "n_canceled": n_pos,
        "n_not_canceled": n - n_pos,
        "pct_canceled": round(n_pos / n * 100, 2),
    }


def save_train_test_rows(
    df: pd.DataFrame,
    train_idx: pd.Index,
    test_idx: pd.Index,
    train_path: Path,
    test_path: Path,
) -> None:
    """Guarda filas completas del dataset FE"""
    train_path.parent.mkdir(parents=True, exist_ok=True)
    df.loc[train_idx].to_csv(train_path, index=False)
    df.loc[test_idx].to_csv(test_path, index=False)


def build_split_report(
    y_train: pd.Series,
    y_test: pd.Series,
    n_features: int,
) -> dict:
    return {
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "n_features_raw": n_features,
        "train": class_balance_report(y_train, "train"),
        "test": class_balance_report(y_test, "test"),
    }


def save_split_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
