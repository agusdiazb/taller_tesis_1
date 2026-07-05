#!/usr/bin/env python3
"""
Paso 4: Tuning con Optuna para los 3 modelos (solo train).

Estrategia:
1) Optimizar AUC-ROC en CV 10 folds para cada modelo.
2) Re-evaluar el mejor trial con AUC/F1/Recall en CV.
3) Guardar best_params y tabla final.

Uso:
    pip install -r requirements.txt
    python3 scripts/run_step4_optuna_all.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from optuna.trial import TrialState

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CV_FOLDS, OPTUNA_TRIALS, OUTPUTS_DIR, RANDOM_STATE, TRAIN_CSV  # noqa: E402
from src.features import get_modeling_column_lists  # noqa: E402
from src.pipelines import build_lr_pipeline, build_rf_pipeline, build_xgb_pipeline  # noqa: E402


OPTUNA_DIR = OUTPUTS_DIR / "optuna"
OPTUNA_DB_PATH = OPTUNA_DIR / "studies.db"


def load_train(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    cols = get_modeling_column_lists()
    feature_cols = cols["numeric"] + cols["categorical"]
    return df[feature_cols], df["y"].astype(int)


def evaluate_cv_metrics(model_name: str, pipeline, X: pd.DataFrame, y: pd.Series, cv) -> dict:
    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring=["roc_auc", "f1", "recall"],
        n_jobs=1,
    )
    return {
        "modelo": model_name,
        "auc_mean": round(float(np.mean(scores["test_roc_auc"])), 4),
        "auc_std": round(float(np.std(scores["test_roc_auc"])), 4),
        "f1_mean": round(float(np.mean(scores["test_f1"])), 4),
        "f1_std": round(float(np.std(scores["test_f1"])), 4),
        "recall_mean": round(float(np.mean(scores["test_recall"])), 4),
        "recall_std": round(float(np.std(scores["test_recall"])), 4),
    }


def objective_lr(trial: optuna.Trial, X: pd.DataFrame, y: pd.Series, cv) -> float:
    C = trial.suggest_float("C", 1e-2, 10.0, log=True)
    penalty = trial.suggest_categorical("penalty", ["l1", "l2"])
    class_weight = trial.suggest_categorical("class_weight", [None, "balanced"])
    pipeline = build_lr_pipeline(
        C=C,
        max_iter=2000,
        penalty=penalty,
        class_weight=class_weight,
    )
    scores = cross_validate(pipeline, X, y, cv=cv, scoring="roc_auc", n_jobs=1)
    return float(np.mean(scores["test_score"]))


def objective_rf(trial: optuna.Trial, X: pd.DataFrame, y: pd.Series, cv) -> float:
    n_estimators = trial.suggest_int("n_estimators", 200, 800, step=100)
    max_depth = trial.suggest_int("max_depth", 6, 24, step=2)
    min_samples_leaf = trial.suggest_int("min_samples_leaf", 1, 8)
    min_samples_split = trial.suggest_int("min_samples_split", 2, 20, step=2)
    max_features = trial.suggest_categorical("max_features", ["sqrt", "log2"])
    class_weight = trial.suggest_categorical("class_weight", [None, "balanced", "balanced_subsample"])
    pipeline = build_rf_pipeline(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        min_samples_split=min_samples_split,
        max_features=max_features,
        class_weight=class_weight,
    )
    scores = cross_validate(pipeline, X, y, cv=cv, scoring="roc_auc", n_jobs=1)
    return float(np.mean(scores["test_score"]))


def objective_xgb(trial: optuna.Trial, X: pd.DataFrame, y: pd.Series, cv) -> float:
    learning_rate = trial.suggest_float("learning_rate", 0.01, 0.2, log=True)
    max_depth = trial.suggest_int("max_depth", 3, 10)
    n_estimators = trial.suggest_int("n_estimators", 200, 900, step=100)
    subsample = trial.suggest_float("subsample", 0.6, 1.0)
    colsample_bytree = trial.suggest_float("colsample_bytree", 0.6, 1.0)
    scale_pos_weight = trial.suggest_float("scale_pos_weight", 1.0, 3.5)
    min_child_weight = trial.suggest_float("min_child_weight", 1.0, 10.0)
    gamma = trial.suggest_float("gamma", 0.0, 5.0)
    pipeline = build_xgb_pipeline(
        learning_rate=learning_rate,
        max_depth=max_depth,
        n_estimators=n_estimators,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        scale_pos_weight=scale_pos_weight,
        min_child_weight=min_child_weight,
        gamma=gamma,
    )
    scores = cross_validate(pipeline, X, y, cv=cv, scoring="roc_auc", n_jobs=1)
    return float(np.mean(scores["test_score"]))


def run_study(model_name: str, objective_fn, target_trials: int, X, y, cv):
    """
    Ejecuta/reanuda un estudio Optuna persistente.

    - Guarda cada trial en SQLite (sobrevive a cortes/interrupciones).
    - Si ya hay trials completados, continúa desde ahí sin repetir.
    """
    OPTUNA_DIR.mkdir(parents=True, exist_ok=True)
    storage_url = f"sqlite:///{OPTUNA_DB_PATH}"
    study_name = f"{model_name}_auc"
    study = optuna.create_study(
        direction="maximize",
        study_name=study_name,
        storage=storage_url,
        load_if_exists=True,
    )

    completed = sum(1 for t in study.trials if t.state == TrialState.COMPLETE)
    remaining = max(target_trials - completed, 0)

    print(
        f"\n--- Optuna {model_name} | objetivo={target_trials} | "
        f"completados={completed} | restantes={remaining} ---"
    )
    if remaining > 0:
        study.optimize(
            lambda t: objective_fn(t, X, y, cv),
            n_trials=remaining,
            show_progress_bar=False,
        )
    else:
        print("Ya alcanzó el objetivo de trials; se reutiliza el mejor resultado guardado.")

    print(f"Best AUC (CV): {study.best_value:.4f}")
    print(f"Best params: {study.best_params}")
    return study


def save_checkpoint(studies: dict, out_json: Path) -> None:
    """Guarda best_params parciales para no perder progreso entre modelos."""
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        k: {"best_value_auc": float(v.best_value), "best_params": v.best_params}
        for k, v in studies.items()
        if len(v.trials) > 0
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def main() -> None:
    if not TRAIN_CSV.exists():
        print(f"ERROR: No existe {TRAIN_CSV}")
        print("Corré primero: pasos 1 y 2.")
        sys.exit(1)

    print("=" * 60)
    print("PASO 4: Optuna para LR + RF + XGB (solo train)")
    print("=" * 60)

    X_train, y_train = load_train(TRAIN_CSV)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    studies = {}
    metrics = []

    out_dir = OUTPUTS_DIR / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "optuna_cv_results.csv"
    out_json = out_dir / "optuna_best_params.json"

    # LR
    lr_study = run_study("Logistic Regression", objective_lr, OPTUNA_TRIALS["lr"], X_train, y_train, cv)
    studies["lr"] = lr_study
    save_checkpoint(studies, out_json)
    lr_pipe = build_lr_pipeline(
        C=lr_study.best_params["C"],
        max_iter=2000,
        penalty=lr_study.best_params["penalty"],
        class_weight=lr_study.best_params["class_weight"],
    )
    metrics.append(evaluate_cv_metrics("Logistic Regression (tuned)", lr_pipe, X_train, y_train, cv))

    # RF
    rf_study = run_study("Random Forest", objective_rf, OPTUNA_TRIALS["rf"], X_train, y_train, cv)
    studies["rf"] = rf_study
    save_checkpoint(studies, out_json)
    rf_pipe = build_rf_pipeline(
        n_estimators=rf_study.best_params["n_estimators"],
        max_depth=rf_study.best_params["max_depth"],
        min_samples_leaf=rf_study.best_params["min_samples_leaf"],
        min_samples_split=rf_study.best_params["min_samples_split"],
        max_features=rf_study.best_params["max_features"],
        class_weight=rf_study.best_params["class_weight"],
    )
    metrics.append(evaluate_cv_metrics("Random Forest (tuned)", rf_pipe, X_train, y_train, cv))

    # XGB (puede fallar por entorno)
    try:
        xgb_study = run_study("XGBoost", objective_xgb, OPTUNA_TRIALS["xgb"], X_train, y_train, cv)
        studies["xgb"] = xgb_study
        save_checkpoint(studies, out_json)
        xgb_pipe = build_xgb_pipeline(
            learning_rate=xgb_study.best_params["learning_rate"],
            max_depth=xgb_study.best_params["max_depth"],
            n_estimators=xgb_study.best_params["n_estimators"],
            subsample=xgb_study.best_params["subsample"],
            colsample_bytree=xgb_study.best_params["colsample_bytree"],
            scale_pos_weight=xgb_study.best_params["scale_pos_weight"],
            min_child_weight=xgb_study.best_params["min_child_weight"],
            gamma=xgb_study.best_params["gamma"],
        )
        metrics.append(evaluate_cv_metrics("XGBoost (tuned)", xgb_pipe, X_train, y_train, cv))
    except Exception as e:
        print(f"\n[WARN] Se omite XGBoost en Optuna por error de entorno: {e}")

    df = pd.DataFrame(metrics).sort_values("auc_mean", ascending=False)
    df["AUC"] = df.apply(lambda r: f"{r['auc_mean']:.4f} ± {r['auc_std']:.4f}", axis=1)
    df["F1"] = df.apply(lambda r: f"{r['f1_mean']:.4f} ± {r['f1_std']:.4f}", axis=1)
    df["Recall"] = df.apply(lambda r: f"{r['recall_mean']:.4f} ± {r['recall_std']:.4f}", axis=1)

    print("\n" + "=" * 60)
    print("RESULTADOS TUNEADOS — CV 10 folds")
    print("=" * 60)
    print(df[["modelo", "AUC", "F1", "Recall"]].to_string(index=False))

    df.to_csv(out_csv, index=False)

    save_checkpoint(studies, out_json)

    print(f"\nGuardado: {out_csv}")
    print(f"Guardado: {out_json}")
    print(f"Storage persistente Optuna: {OPTUNA_DB_PATH}")


if __name__ == "__main__":
    main()

