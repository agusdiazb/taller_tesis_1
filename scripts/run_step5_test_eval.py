#!/usr/bin/env python3
"""
Paso 5: Evaluación final en test de modelos tuneados.

Qué hace:
1) Lee best_params desde outputs/tables/optuna_best_params.json
2) Re-entrena cada modelo tuneado en TODO train
3) Evalúa en test (una sola vez) con threshold=0.5
4) Guarda tabla de métricas y probabilidades por modelo

Uso:
    python3 scripts/run_step5_test_eval.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import OUTPUTS_DIR, TEST_CSV, TRAIN_CSV  # noqa: E402
from src.features import get_modeling_column_lists  # noqa: E402
from src.pipelines import build_lr_pipeline, build_rf_pipeline, build_xgb_pipeline  # noqa: E402


def load_xy(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    cols = get_modeling_column_lists()
    feature_cols = cols["numeric"] + cols["categorical"]
    return df[feature_cols], df["y"].astype(int)


def evaluate_probs(y_true: pd.Series, probs: np.ndarray, threshold: float = 0.5) -> dict:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()

    roc_auc = roc_auc_score(y_true, probs)
    precision = precision_score(y_true, preds, zero_division=0)
    recall = recall_score(y_true, preds, zero_division=0)
    f1 = f1_score(y_true, preds, zero_division=0)

    # AUC-PR (útil en desbalance)
    p, r, _ = precision_recall_curve(y_true, probs)
    pr_auc = auc(r, p)

    return {
        "auc_roc_test": round(float(roc_auc), 4),
        "auc_pr_test": round(float(pr_auc), 4),
        "precision_test": round(float(precision), 4),
        "recall_test": round(float(recall), 4),
        "f1_test": round(float(f1), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "threshold": threshold,
    }


def build_pipeline_from_best(model_key: str, best_params: dict):
    if model_key == "lr":
        return build_lr_pipeline(
            C=float(best_params["C"]),
            max_iter=2000,
            penalty=best_params["penalty"],
            class_weight=best_params["class_weight"],
        )
    if model_key == "rf":
        return build_rf_pipeline(
            n_estimators=int(best_params["n_estimators"]),
            max_depth=int(best_params["max_depth"]),
            min_samples_leaf=int(best_params["min_samples_leaf"]),
            min_samples_split=int(best_params["min_samples_split"]),
            max_features=best_params["max_features"],
            class_weight=best_params["class_weight"],
        )
    if model_key == "xgb":
        return build_xgb_pipeline(
            learning_rate=float(best_params["learning_rate"]),
            max_depth=int(best_params["max_depth"]),
            n_estimators=int(best_params["n_estimators"]),
            subsample=float(best_params["subsample"]),
            colsample_bytree=float(best_params["colsample_bytree"]),
            scale_pos_weight=float(best_params["scale_pos_weight"]),
            min_child_weight=float(best_params["min_child_weight"]),
            gamma=float(best_params["gamma"]),
        )
    raise ValueError(f"Modelo no soportado: {model_key}")


def main() -> None:
    best_params_path = OUTPUTS_DIR / "tables" / "optuna_best_params.json"
    if not TRAIN_CSV.exists() or not TEST_CSV.exists():
        print("ERROR: Faltan train/test. Corré pasos 1 y 2.")
        sys.exit(1)
    if not best_params_path.exists():
        print(f"ERROR: No existe {best_params_path}")
        print("Corré primero: python3 scripts/run_step4_optuna_all.py")
        sys.exit(1)

    print("=" * 60)
    print("PASO 5: Evaluación final en TEST (modelos tuneados)")
    print("=" * 60)

    X_train, y_train = load_xy(TRAIN_CSV)
    X_test, y_test = load_xy(TEST_CSV)

    with open(best_params_path, "r", encoding="utf-8") as f:
        tuned = json.load(f)

    model_name_map = {"lr": "Logistic Regression", "rf": "Random Forest", "xgb": "XGBoost"}
    available_keys = [k for k in ["lr", "rf", "xgb"] if k in tuned]
    if not available_keys:
        print("ERROR: optuna_best_params.json no contiene modelos esperados (lr/rf/xgb).")
        sys.exit(1)

    rows = []
    proba_df = pd.DataFrame({"y_true": y_test.values}, index=X_test.index)

    for key in available_keys:
        print(f"\nEvaluando {model_name_map[key]}...")
        best_params = tuned[key]["best_params"]
        pipeline = build_pipeline_from_best(key, best_params)
        pipeline.fit(X_train, y_train)
        probs = pipeline.predict_proba(X_test)[:, 1]
        metrics = evaluate_probs(y_test, probs, threshold=0.5)
        metrics["modelo"] = model_name_map[key]
        rows.append(metrics)
        proba_df[f"proba_{key}"] = probs

        print(
            f"AUC={metrics['auc_roc_test']:.4f} | "
            f"F1={metrics['f1_test']:.4f} | "
            f"Recall={metrics['recall_test']:.4f}"
        )

    result_df = pd.DataFrame(rows).sort_values("auc_roc_test", ascending=False)
    result_df["Confusion"] = result_df.apply(
        lambda r: f"TN={r['tn']} FP={r['fp']} FN={r['fn']} TP={r['tp']}", axis=1
    )

    print("\n" + "=" * 60)
    print("RESULTADOS TEST (threshold=0.5)")
    print("=" * 60)
    print(
        result_df[
            ["modelo", "auc_roc_test", "auc_pr_test", "f1_test", "recall_test", "precision_test", "Confusion"]
        ].to_string(index=False)
    )

    out_dir = OUTPUTS_DIR / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_metrics_csv = out_dir / "test_eval_tuned_models.csv"
    out_probs_csv = out_dir / "test_pred_probs_tuned_models.csv"

    result_df.to_csv(out_metrics_csv, index=False)
    proba_df.to_csv(out_probs_csv, index=False)

    print(f"\nGuardado: {out_metrics_csv}")
    print(f"Guardado: {out_probs_csv}")


if __name__ == "__main__":
    main()

