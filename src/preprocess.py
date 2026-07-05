"""Orquestación: carga → limpieza → feature engineering."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .clean import clean_dataframe
from .features import (
    build_features,
    build_target,
    get_modeling_column_lists,
    validate_engineered_features,
)
from .load_data import load_raw_dataset


def run_clean_and_feature_engineering(
    cache_csv: Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Ejecuta el paso 1 completo del pipeline.

    Returns
    -------
    df_fe : DataFrame con target binario y todas las columnas (originales + derivadas)
    pipeline_report : dict con reportes de limpieza, FE y columnas de modelado
    """
    df_raw = load_raw_dataset(cache_csv=cache_csv)
    df_clean, clean_report = clean_dataframe(df_raw)
    df_fe = build_features(df_clean)
    df_fe = build_target(df_fe)

    fe_checks = validate_engineered_features(df_fe)
    modeling_cols = get_modeling_column_lists()

    pipeline_report = {
        "clean": clean_report,
        "feature_engineering": fe_checks,
        "modeling_columns": modeling_cols,
        "n_rows_raw": len(df_raw),
        "n_rows_modeling": len(df_fe),
    }
    return df_fe, pipeline_report


def save_processed(df: pd.DataFrame, path: Path) -> None:
    """Guarda en CSV o Parquet según la extensión del path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)
