#!/usr/bin/env python3
"""
Paso 6: Robustez por semillas + ensamble de probabilidades (RF y XGBoost).

Qué hace:
1) Lee best_params tuneados de Optuna.
2) Re-entrena RF y XGB con 10 semillas distintas.
3) Evalúa cada seed en test.
4) Promedia probabilidades por modelo (ensemble por semillas).
5) Guarda tabla de robustez (mean±std) y métricas del ensemble.

Nota metodológica:
- La métrica oficial para comparar modelos en este paso es la del
  ensamble de semillas (promedio de probabilidades), no la de seeds
  individuales. Las métricas por seed quedan como diagnóstico de robustez.

Uso:
    python3 scripts/run_step6_seed_ensemble.py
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
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ENSEMBLE_SEEDS, OUTPUTS_DIR, TEST_CSV, TRAIN_CSV  # noqa: E402
from src.features import get_modeling_column_lists  # noqa: E402
from src.pipelines import build_rf_pipeline, build_xgb_pipeline  # noqa: E402


def load_xy(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    cols = get_modeling_column_lists()
    feature_cols = cols["numeric"] + cols["categorical"]
    return df[feature_cols], df["y"].astype(int)


def evaluate_probs(y_true: pd.Series, probs: np.ndarray, threshold: float = 0.5) -> dict:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    p, r, _ = precision_recall_curve(y_true, probs)
    return {
        "auc_roc": float(roc_auc_score(y_true, probs)),
        "auc_pr": float(auc(r, p)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "threshold": threshold,
    }


def rf_pipeline_from_best(best_params: dict, seed: int):
    return build_rf_pipeline(
        n_estimators=int(best_params["n_estimators"]),
        max_depth=int(best_params["max_depth"]),
        min_samples_leaf=int(best_params["min_samples_leaf"]),
        min_samples_split=int(best_params["min_samples_split"]),
        max_features=best_params["max_features"],
        class_weight=best_params["class_weight"],
    ).set_params(model__random_state=seed)


def xgb_pipeline_from_best(best_params: dict, seed: int):
    return build_xgb_pipeline(
        learning_rate=float(best_params["learning_rate"]),
        max_depth=int(best_params["max_depth"]),
        n_estimators=int(best_params["n_estimators"]),
        subsample=float(best_params["subsample"]),
        colsample_bytree=float(best_params["colsample_bytree"]),
        scale_pos_weight=float(best_params["scale_pos_weight"]),
        min_child_weight=float(best_params["min_child_weight"]),
        gamma=float(best_params["gamma"]),
    ).set_params(model__random_state=seed)


def summarize_seed_metrics(df_seed: pd.DataFrame, model_label: str) -> dict:
    return {
        "modelo": model_label,
        "auc_roc_mean": round(df_seed["auc_roc"].mean(), 4),
        "auc_roc_std": round(df_seed["auc_roc"].std(ddof=0), 4),
        "f1_mean": round(df_seed["f1"].mean(), 4),
        "f1_std": round(df_seed["f1"].std(ddof=0), 4),
        "recall_mean": round(df_seed["recall"].mean(), 4),
        "recall_std": round(df_seed["recall"].std(ddof=0), 4),
        "precision_mean": round(df_seed["precision"].mean(), 4),
        "precision_std": round(df_seed["precision"].std(ddof=0), 4),
    }


def main() -> None:
    best_params_path = OUTPUTS_DIR / "tables" / "optuna_best_params.json"
    if not TRAIN_CSV.exists() or not TEST_CSV.exists():
        print("ERROR: Faltan train/test. Corré pasos 1 y 2.")
        sys.exit(1)
    if not best_params_path.exists():
        print(f"ERROR: No existe {best_params_path}")
        print("Corré primero: python3 scripts/run_step4_optuna_all.py")
        sys.exit(1)

    with open(best_params_path, "r", encoding="utf-8") as f:
        tuned = json.load(f)

    if "rf" not in tuned and "xgb" not in tuned:
        print("ERROR: No hay params de RF/XGB en optuna_best_params.json")
        sys.exit(1)

    X_train, y_train = load_xy(TRAIN_CSV)
    X_test, y_test = load_xy(TEST_CSV)

    print("=" * 60)
    print("PASO 6: Ensamble por semillas (RF/XGB)")
    print("=" * 60)
    print(f"Seeds: {ENSEMBLE_SEEDS}")

    seed_rows = []
    proba_df = pd.DataFrame({"y_true": y_test.values}, index=X_test.index)
    summary_rows = []

    # ---------- RF ----------
    if "rf" in tuned:
        rf_best = tuned["rf"]["best_params"]
        rf_seed_probs = []
        print("\nRandom Forest:")
        for s in ENSEMBLE_SEEDS:
            pipe = rf_pipeline_from_best(rf_best, seed=s)
            pipe.fit(X_train, y_train)
            probs = pipe.predict_proba(X_test)[:, 1]
            rf_seed_probs.append(probs)
            m = evaluate_probs(y_test, probs, threshold=0.5)
            m.update({"modelo": "Random Forest", "seed": s, "kind": "single_seed"})
            seed_rows.append(m)
            print(f"  seed={s}: AUC={m['auc_roc']:.4f} F1={m['f1']:.4f} Recall={m['recall']:.4f}")

        rf_seed_probs_arr = np.vstack(rf_seed_probs)
        rf_ens_probs = rf_seed_probs_arr.mean(axis=0)
        proba_df["proba_rf_ensemble"] = rf_ens_probs
        ens_m = evaluate_probs(y_test, rf_ens_probs, threshold=0.5)
        ens_m.update({"modelo": "Random Forest", "seed": -1, "kind": "seed_ensemble"})
        seed_rows.append(ens_m)
        summary_rows.append(summarize_seed_metrics(pd.DataFrame([r for r in seed_rows if r["modelo"] == "Random Forest" and r["kind"] == "single_seed"]), "Random Forest"))
        print(f"  ensemble: AUC={ens_m['auc_roc']:.4f} F1={ens_m['f1']:.4f} Recall={ens_m['recall']:.4f}")

    # ---------- XGB ----------
    if "xgb" in tuned:
        xgb_best = tuned["xgb"]["best_params"]
        xgb_seed_probs = []
        print("\nXGBoost:")
        for s in ENSEMBLE_SEEDS:
            pipe = xgb_pipeline_from_best(xgb_best, seed=s)
            pipe.fit(X_train, y_train)
            probs = pipe.predict_proba(X_test)[:, 1]
            xgb_seed_probs.append(probs)
            m = evaluate_probs(y_test, probs, threshold=0.5)
            m.update({"modelo": "XGBoost", "seed": s, "kind": "single_seed"})
            seed_rows.append(m)
            print(f"  seed={s}: AUC={m['auc_roc']:.4f} F1={m['f1']:.4f} Recall={m['recall']:.4f}")

        xgb_seed_probs_arr = np.vstack(xgb_seed_probs)
        xgb_ens_probs = xgb_seed_probs_arr.mean(axis=0)
        proba_df["proba_xgb_ensemble"] = xgb_ens_probs
        ens_m = evaluate_probs(y_test, xgb_ens_probs, threshold=0.5)
        ens_m.update({"modelo": "XGBoost", "seed": -1, "kind": "seed_ensemble"})
        seed_rows.append(ens_m)
        summary_rows.append(summarize_seed_metrics(pd.DataFrame([r for r in seed_rows if r["modelo"] == "XGBoost" and r["kind"] == "single_seed"]), "XGBoost"))
        print(f"  ensemble: AUC={ens_m['auc_roc']:.4f} F1={ens_m['f1']:.4f} Recall={ens_m['recall']:.4f}")

    df_seed = pd.DataFrame(seed_rows)
    df_summary = pd.DataFrame(summary_rows)
    df_ensemble = df_seed[df_seed["kind"] == "seed_ensemble"].copy()
    if not df_ensemble.empty:
        df_ensemble = df_ensemble[
            ["modelo", "auc_roc", "auc_pr", "f1", "recall", "precision", "tn", "fp", "fn", "tp", "threshold"]
        ].sort_values("auc_roc", ascending=False)
    official_row = df_ensemble.iloc[0].copy() if not df_ensemble.empty else None

    print("\n" + "=" * 60)
    print("RESULTADOS STEP 6")
    print("=" * 60)
    if official_row is not None:
        print("MÉTRICA OFICIAL (ensamble por semillas):")
        print(
            f"  Modelo ganador: {official_row['modelo']} | "
            f"AUC={official_row['auc_roc']:.4f} | "
            f"F1={official_row['f1']:.4f} | "
            f"Recall={official_row['recall']:.4f} | "
            f"Precision={official_row['precision']:.4f}"
        )
        print("  (Estas métricas son las que van en el cuerpo principal del informe.)")
    if not df_summary.empty:
        print("\nDiagnóstico de robustez por seed (recomendado para anexo):")
        tmp = df_summary.copy()
        tmp["AUC seeds"] = tmp.apply(lambda r: f"{r['auc_roc_mean']:.4f} ± {r['auc_roc_std']:.4f}", axis=1)
        tmp["F1 seeds"] = tmp.apply(lambda r: f"{r['f1_mean']:.4f} ± {r['f1_std']:.4f}", axis=1)
        tmp["Recall seeds"] = tmp.apply(lambda r: f"{r['recall_mean']:.4f} ± {r['recall_std']:.4f}", axis=1)
        print(tmp[["modelo", "AUC seeds", "F1 seeds", "Recall seeds"]].to_string(index=False))
    if not df_ensemble.empty:
        print("\nMétricas de ensamble por modelo (referencia):")
        print(df_ensemble[["modelo", "auc_roc", "f1", "recall", "precision"]].to_string(index=False))

    out_dir = OUTPUTS_DIR / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_seed = out_dir / "seed_robustness_per_model.csv"
    out_summary = out_dir / "seed_robustness_summary.csv"
    out_ensemble = out_dir / "seed_ensemble_test_metrics.csv"
    out_official = out_dir / "official_test_metric_seed_ensemble.csv"
    out_probs = out_dir / "test_pred_probs_seed_ensembles.csv"

    df_seed.to_csv(out_seed, index=False)
    df_summary.to_csv(out_summary, index=False)
    df_ensemble.to_csv(out_ensemble, index=False)
    if official_row is not None:
        pd.DataFrame([official_row]).to_csv(out_official, index=False)
    proba_df.to_csv(out_probs, index=False)

    print(f"\nGuardado: {out_seed}")
    print(f"Guardado: {out_summary}")
    print(f"Guardado: {out_ensemble}")
    if official_row is not None:
        print(f"Guardado: {out_official}")
    print(f"Guardado: {out_probs}")


if __name__ == "__main__":
    main()

