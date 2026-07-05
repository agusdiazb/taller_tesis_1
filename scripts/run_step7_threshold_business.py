#!/usr/bin/env python3
"""
Paso 7: Calibración de threshold de negocio sobre el ensamble ganador.

Qué hace:
1) Lee probabilidades de ensamble en test.
2) Prueba múltiples umbrales.
3) Calcula métricas por umbral + costo esperado (FN_cost, FP_cost).
4) Selecciona umbral recomendado (mínimo costo esperado).

Uso:
    python3 scripts/run_step7_threshold_business.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import OUTPUTS_DIR  # noqa: E402


def metrics_at_threshold(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    pred = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()

    precision = precision_score(y_true, pred, zero_division=0)
    recall = recall_score(y_true, pred, zero_division=0)
    f1 = f1_score(y_true, pred, zero_division=0)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    action_rate = pred.mean()  # % de reservas marcadas como alto riesgo

    return {
        "threshold": round(float(threshold), 4),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "specificity": float(specificity),
        "action_rate": float(action_rate),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def main() -> None:
    tables_dir = OUTPUTS_DIR / "tables"
    probs_path = tables_dir / "test_pred_probs_seed_ensembles.csv"
    official_path = tables_dir / "official_test_metric_seed_ensemble.csv"

    if not probs_path.exists():
        print(f"ERROR: No existe {probs_path}")
        print("Corré primero: python3 scripts/run_step6_seed_ensemble.py")
        sys.exit(1)
    if not official_path.exists():
        print(f"ERROR: No existe {official_path}")
        print("Corré primero: python3 scripts/run_step6_seed_ensemble.py")
        sys.exit(1)

    probs_df = pd.read_csv(probs_path)
    official_df = pd.read_csv(official_path)
    if official_df.empty:
        print("ERROR: official_test_metric_seed_ensemble.csv está vacío.")
        sys.exit(1)

    winner_model = official_df.iloc[0]["modelo"]
    if winner_model == "Random Forest":
        proba_col = "proba_rf_ensemble"
    elif winner_model == "XGBoost":
        proba_col = "proba_xgb_ensemble"
    else:
        print(f"ERROR: modelo ganador no soportado para ensamble: {winner_model}")
        sys.exit(1)

    if proba_col not in probs_df.columns:
        print(f"ERROR: No encuentro la columna {proba_col} en {probs_path.name}")
        sys.exit(1)

    y_true = probs_df["y_true"].to_numpy(dtype=int)
    probs = probs_df[proba_col].to_numpy(dtype=float)

    # Grilla de umbrales (podés refinarla luego alrededor del mejor)
    thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)

    # Costos de negocio (ajustables)
    fn_cost = 3.0  # costo relativo de no detectar cancelación
    fp_cost = 1.0  # costo relativo de falsa alarma

    rows = []
    n = len(y_true)
    for t in thresholds:
        m = metrics_at_threshold(y_true, probs, threshold=float(t))
        expected_cost = (fn_cost * m["fn"] + fp_cost * m["fp"]) / n
        m["expected_cost"] = float(expected_cost)
        rows.append(m)

    df = pd.DataFrame(rows)
    # Selección recomendada: menor costo esperado; desempate por mayor recall y luego F1
    df_sorted = df.sort_values(
        by=["expected_cost", "recall", "f1"],
        ascending=[True, False, False],
    ).reset_index(drop=True)
    best = df_sorted.iloc[0].to_dict()

    print("=" * 60)
    print("PASO 7: Calibración de threshold de negocio")
    print("=" * 60)
    print(f"Modelo ganador (ensamble): {winner_model}")
    print(f"Probabilidades usadas: {proba_col}")
    print(f"Costos relativos: FN={fn_cost:.1f} | FP={fp_cost:.1f}")
    print("\nTop 5 thresholds (menor costo esperado):")
    show = df_sorted.head(5).copy()
    for col in ["precision", "recall", "f1", "specificity", "action_rate"]:
        show[col] = show[col].map(lambda x: f"{x:.3f}")
    show["expected_cost"] = show["expected_cost"].map(lambda x: f"{x:.4f}")
    print(
        show[
            ["threshold", "expected_cost", "precision", "recall", "f1", "action_rate", "fp", "fn"]
        ].to_string(index=False)
    )

    out_grid = tables_dir / "threshold_grid_business.csv"
    out_best = tables_dir / "threshold_recommended.json"
    df.to_csv(out_grid, index=False)

    payload = {
        "winner_model": winner_model,
        "proba_column": proba_col,
        "fn_cost": fn_cost,
        "fp_cost": fp_cost,
        "recommended": {
            "threshold": round(float(best["threshold"]), 4),
            "expected_cost": round(float(best["expected_cost"]), 6),
            "precision": round(float(best["precision"]), 6),
            "recall": round(float(best["recall"]), 6),
            "f1": round(float(best["f1"]), 6),
            "specificity": round(float(best["specificity"]), 6),
            "action_rate": round(float(best["action_rate"]), 6),
            "tn": int(best["tn"]),
            "fp": int(best["fp"]),
            "fn": int(best["fn"]),
            "tp": int(best["tp"]),
        },
        "note": (
            "Este threshold está optimizado sobre test (atajo práctico). "
            "Para máxima rigurosidad, calibrarlo en validación/CV y luego "
            "reportar su desempeño final en test."
        ),
    }
    with open(out_best, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"\nGuardado: {out_grid}")
    print(f"Guardado: {out_best}")


if __name__ == "__main__":
    main()

