#!/usr/bin/env python3
"""
Paso 2: Split 70/30 estratificado + encoding (One-Hot ajustado solo en train).

Uso (desde taller_tesis_1/):
    python3 scripts/run_step2_split_encode.py

Requisito: haber corrido antes run_step1_clean_fe.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    DATA_PROCESSED_DIR,
    FE_CSV,
    PREPROCESSOR_PATH,
    TEST_CSV,
    TRAIN_CSV,
)
from src.encode import (  # noqa: E402
    build_preprocessor,
    fit_transform_train,
    save_preprocessor,
    transform_test,
)
from src.split import (  # noqa: E402
    build_split_report,
    get_modeling_frame,
    load_fe_dataset,
    save_split_report,
    save_train_test_rows,
    stratified_train_test_split,
)


def main() -> None:
    if not FE_CSV.exists():
        print(f"ERROR: No existe {FE_CSV}")
        print("Corré primero: python3 scripts/run_step1_clean_fe.py")
        sys.exit(1)

    print("=" * 60)
    print("PASO 2: Split 70/30 + Encoding (fit en train)")
    print("=" * 60)

    df = load_fe_dataset(FE_CSV)
    X, y = get_modeling_frame(df)

    X_train, X_test, y_train, y_test = stratified_train_test_split(X, y)

    # Guardar filas completas (todas las columnas del paso 1) por índice
    save_train_test_rows(df, X_train.index, X_test.index, TRAIN_CSV, TEST_CSV)

    # Encoding: aprender categorías solo con train
    preprocessor = build_preprocessor()
    preprocessor, X_train_enc = fit_transform_train(preprocessor, X_train)
    X_test_enc = transform_test(preprocessor, X_test)

    save_preprocessor(preprocessor, PREPROCESSOR_PATH)

    # Matrices codificadas (para inspección; Optuna en paso 3 usará pipeline + train.fe.csv)
    X_train_enc.to_csv(DATA_PROCESSED_DIR / "X_train_encoded.csv")
    X_test_enc.to_csv(DATA_PROCESSED_DIR / "X_test_encoded.csv")
    y_train.to_csv(DATA_PROCESSED_DIR / "y_train.csv", index=False, header=["y"])
    y_test.to_csv(DATA_PROCESSED_DIR / "y_test.csv", index=False, header=["y"])

    report = build_split_report(y_train, y_test, n_features=X.shape[1])
    report["n_features_after_onehot"] = int(X_train_enc.shape[1])
    report["feature_names"] = X_train_enc.columns.tolist()

    report_path = DATA_PROCESSED_DIR / "step2_split_report.json"
    save_split_report(report, report_path)

    print(f"\nFilas train: {len(y_train):,}  |  test: {len(y_test):,}")
    print(f"Tasa cancelación train: {report['train']['pct_canceled']}%")
    print(f"Tasa cancelación test:  {report['test']['pct_canceled']}%")
    print(f"Columnas antes de One-Hot: {X.shape[1]}")
    print(f"Columnas después de One-Hot: {X_train_enc.shape[1]}")
    print(f"\nGuardado:")
    print(f"  {TRAIN_CSV}")
    print(f"  {TEST_CSV}")
    print(f"  {PREPROCESSOR_PATH}")
    print(f"  {report_path}")
    print(
        "\nNota: En el paso 3 (Optuna + CV), el preprocessor se volverá a ajustar "
        "dentro de cada fold con un Pipeline de sklearn para evitar leakage."
    )


if __name__ == "__main__":
    main()
