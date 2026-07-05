#!/usr/bin/env python3
"""
Paso 3a: Baselines sin tuning — CV 10 folds en train.

Compara LR, Random Forest y XGBoost con parámetros por defecto.
Objetivo: verificar que el pipeline funciona y tener una primera
tabla de AUC/F1/Recall antes de Optuna.

Uso:
    pip install scikit-learn xgboost
    python3 scripts/run_step3_baselines.py

"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CV_FOLDS, OUTPUTS_DIR, RANDOM_STATE, TEST_CSV, TRAIN_CSV  # noqa: E402
from src.features import get_modeling_column_lists  # noqa: E402
from src.pipelines import build_lr_pipeline, build_rf_pipeline, build_xgb_pipeline  # noqa: E402


def load_train(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    cols = get_modeling_column_lists()
    feature_cols = cols["numeric"] + cols["categorical"]
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(
            "Faltan columnas de feature engineering en train.fe.csv: "
            f"{missing}. Probablemente corriste el paso 3 con archivos "
            "generados antes de la última versión de features.py. "
            "Re-corré paso 1 y paso 2."
        )
    return df[feature_cols], df["y"].astype(int)

def sanity_checks(X: pd.DataFrame, y: pd.Series) -> None:
    """
    Chequeos mínimos para evitar warnings por datos corruptos.
    """
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    if num_cols:
        arr = X[num_cols].to_numpy(dtype=float)
        if not np.isfinite(arr).all():
            raise ValueError(
                "Se detectaron NaN/Inf en columnas numéricas del train. "
                "Revisar pipeline de feature engineering."
            )
    if y.isna().any():
        raise ValueError("Se detectaron NaN en la variable objetivo y.")

def run_cv(name: str, pipeline, X: pd.DataFrame, y: pd.Series,
           cv: StratifiedKFold) -> dict:
    print(f"  Evaluando {name}...", end=" ", flush=True)
    scores = cross_validate(
        pipeline, X, y, cv=cv,
        scoring=["roc_auc", "f1", "recall"],
        n_jobs=1,  # el modelo ya usa n_jobs=-1 internamente
    )
    result = {
        "modelo": name,
        "auc_mean": round(float(np.mean(scores["test_roc_auc"])), 4),
        "auc_std": round(float(np.std(scores["test_roc_auc"])), 4),
        "f1_mean": round(float(np.mean(scores["test_f1"])), 4),
        "f1_std": round(float(np.std(scores["test_f1"])), 4),
        "recall_mean": round(float(np.mean(scores["test_recall"])), 4),
        "recall_std": round(float(np.std(scores["test_recall"])), 4),
    }
    print(f"AUC={result['auc_mean']:.4f} ± {result['auc_std']:.4f}")
    return result


def main() -> None:
    if not TRAIN_CSV.exists():
        print(f"ERROR: No existe {TRAIN_CSV}")
        print("Corré primero: python3 scripts/run_step1_clean_fe.py && python3 scripts/run_step2_split_encode.py")
        sys.exit(1)

    print("=" * 60)
    print("PASO 3a: Baselines — CV 10 folds (solo train, sin tocar test)")
    print("=" * 60)

    try:
        X_train, y_train = load_train(TRAIN_CSV)
    except ValueError as e:
        print(f"ERROR: {e}")
        print("Corré en orden:")
        print("  1) python3 scripts/run_step1_clean_fe.py")
        print("  2) python3 scripts/run_step2_split_encode.py")
        print("  3) python3 scripts/run_step3_baselines.py")
        sys.exit(1)
    sanity_checks(X_train, y_train)

    # Silenciar warnings numéricos benignos de sklearn internos a matmul
    warnings.filterwarnings(
        "ignore",
        message=".*invalid value encountered in matmul.*",
        category=RuntimeWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message=".*overflow encountered in matmul.*",
        category=RuntimeWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message=".*divide by zero encountered in matmul.*",
        category=RuntimeWarning,
    )
    print(f"\nTrain: {len(y_train):,} filas | {X_train.shape[1]} features (pre-encoding)")
    print(f"Tasa cancelación: {y_train.mean()*100:.2f}%\n")

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    modelos = [
        ("Logistic Regression", build_lr_pipeline()),
        ("Random Forest", build_rf_pipeline()),
    ]
    try:
        modelos.append(("XGBoost", build_xgb_pipeline()))
    except Exception as e:
        print("\n[WARN] XGBoost no disponible en este entorno.")
        print(f"       Motivo: {type(e).__name__}: {e}")
        print("       Seguimos con Logistic Regression + Random Forest.")
        print("       Para habilitar XGBoost en macOS: brew install libomp")

    results = []
    for name, pipeline in modelos:
        r = run_cv(name, pipeline, X_train, y_train, cv)
        results.append(r)

    print("\n" + "=" * 60)
    print("TABLA COMPARATIVA — CV 10 folds (parámetros por defecto)")
    print("=" * 60)
    df_res = pd.DataFrame(results)
    df_res["AUC"] = df_res.apply(lambda r: f"{r['auc_mean']:.4f} ± {r['auc_std']:.4f}", axis=1)
    df_res["F1"] = df_res.apply(lambda r: f"{r['f1_mean']:.4f} ± {r['f1_std']:.4f}", axis=1)
    df_res["Recall"] = df_res.apply(lambda r: f"{r['recall_mean']:.4f} ± {r['recall_std']:.4f}", axis=1)
    print(df_res[["modelo", "AUC", "F1", "Recall"]].to_string(index=False))

    out_dir = OUTPUTS_DIR / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "baselines_cv.json"
    out_csv = out_dir / "baselines_cv.csv"

    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    df_res[["modelo", "auc_mean", "auc_std", "f1_mean", "f1_std",
            "recall_mean", "recall_std"]].to_csv(out_csv, index=False)

    print(f"\nGuardado: {out_csv}")
    print("\nPróximo paso:")
    print("  - Si ya funciona XGBoost: continuar con tuning de los 3 modelos.")
    print("  - Si XGBoost sigue sin entorno nativo: tunear LR+RF y luego reintentar XGBoost.")


if __name__ == "__main__":
    main()
