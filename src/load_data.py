"""Carga del dataset desde Kaggle Hub."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from .config import DATA_RAW_DIR, KAGGLE_DATASET

def _find_csv_in_kagglehub_cache() -> Path | None:
    """Busca el CSV en ~/.cache/kagglehub/... (descarga previa del notebook)."""
    base = (
        Path.home()
        / ".cache"
        / "kagglehub"
        / "datasets"
        / "ahsan81"
        / "hotel-reservations-classification-dataset"
        / "versions"
    )
    if not base.exists():
        return None
    matches = sorted(base.glob("*/Hotel Reservations.csv"))
    if not matches:
        matches = sorted(base.glob("*/*.csv"))
    return matches[0] if matches else None


def load_raw_dataset(cache_csv: Path | None = None) -> pd.DataFrame:
    """
    Lee el CSV de reservas hoteleras.

    Orden de búsqueda:
    1. cache_csv explícito (data/raw/*.csv)
    2. Caché local de kagglehub (~/.cache/kagglehub/...)
    3. Descarga vía kagglehub.dataset_download

    Returns
    -------
    pd.DataFrame
    """
    if cache_csv is not None and cache_csv.exists():
        return pd.read_csv(cache_csv)

    if DATA_RAW_DIR.exists():
        csvs = sorted(DATA_RAW_DIR.glob("*.csv"))
        if csvs:
            return pd.read_csv(csvs[0])

    cached = _find_csv_in_kagglehub_cache()
    if cached is not None:
        DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
        local_copy = DATA_RAW_DIR / cached.name
        if not local_copy.exists():
            df = pd.read_csv(cached)
            df.to_csv(local_copy, index=False)
            return df
        return pd.read_csv(local_copy)

    import kagglehub

    path = kagglehub.dataset_download(KAGGLE_DATASET)
    files = os.listdir(path)
    csv_name = next(f for f in files if f.endswith(".csv"))
    csv_path = Path(path) / csv_name

    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    local_copy = DATA_RAW_DIR / csv_name
    df = pd.read_csv(csv_path)
    if not local_copy.exists():
        df.to_csv(local_copy, index=False)
    return df
