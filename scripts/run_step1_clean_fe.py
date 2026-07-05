#!/usr/bin/env python3
"""
Paso 1: Limpieza + Feature Engineering.

Uso (desde taller_tesis_1/):
    python scripts/run_step1_clean_fe.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import DATA_PROCESSED_DIR, DATA_RAW_DIR  # noqa: E402
from src.preprocess import run_clean_and_feature_engineering, save_processed  # noqa: E402


def main() -> None:
    cache = None
    raw_dir = DATA_RAW_DIR
    if raw_dir.exists():
        csvs = list(raw_dir.glob("*.csv"))
        if csvs:
            cache = csvs[0]

    print("=" * 60)
    print("PASO 1: Limpieza + Feature Engineering")
    print("=" * 60)

    df, report = run_clean_and_feature_engineering(cache_csv=cache)

    clean = report["clean"]
    fe = report["feature_engineering"]
    cols = report["modeling_columns"]

    print(f"\nFilas: {report['n_rows_raw']:,} → {report['n_rows_modeling']:,} "
          f"(eliminadas: {clean['filas_eliminadas']})")
    print(f"Fechas inválidas eliminadas: {clean.get('filas_fecha_invalida', 0)}")
    print("\nChequeos de consistencia (filas conservadas):")
    for k, v in clean["chequeos"].items():
        print(f"  - {k}: {v:,}")

    print("\nValidación feature engineering:")
    for k, v in fe.items():
        print(f"  - {k}: {v}")

    print("\nColumnas para modelado (pre-encoding):")
    print(f"  Numéricas ({len(cols['numeric'])}): {', '.join(cols['numeric'])}")
    print(f"  Categóricas ({len(cols['categorical'])}): {', '.join(cols['categorical'])}")
    print(f"  Excluidas: {', '.join(cols['dropped'])}")

    out_csv = DATA_PROCESSED_DIR / "hotel_reservations_fe.csv"
    out_report = DATA_PROCESSED_DIR / "step1_report.json"

    save_processed(df, out_csv)
    with open(out_report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)

    print(f"\nGuardado: {out_csv}")
    print(f"Reporte:  {out_report}")
    print("\nTasa global de cancelación (y=1): "
          f"{df['y'].mean()*100:.2f}%")


if __name__ == "__main__":
    main()
