#!/usr/bin/env python3
"""
Paso 8: Post-análisis del modelo final.

Genera:
1) Curvas ROC y PR (modelos tuneados disponibles).
2) Matriz de confusión del modelo ganador (threshold 0.50 y threshold de negocio).
3) Importancia de variables (RF/XGB).
4) SHAP summary del modelo ganador (si paquete shap está disponible).

Uso:
    python3 scripts/run_step8_post_analysis.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    auc,
    confusion_matrix,
    precision_recall_curve,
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


def plot_roc_curves(y_test: pd.Series, model_probs: dict, out_path: Path) -> None:
    plt.figure(figsize=(8, 6))
    for label, probs in model_probs.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_auc = roc_auc_score(y_test, probs)
        plt.plot(fpr, tpr, label=f"{label} (AUC={roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.6)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC en test (modelos tuneados)")
    plt.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_pr_curves(y_test: pd.Series, model_probs: dict, out_path: Path) -> None:
    plt.figure(figsize=(8, 6))
    for label, probs in model_probs.items():
        precision, recall, _ = precision_recall_curve(y_test, probs)
        pr_auc = auc(recall, precision)
        plt.plot(recall, precision, label=f"{label} (AUC-PR={pr_auc:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall en test (modelos tuneados)")
    plt.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_confusion(y_true: pd.Series, probs: np.ndarray, threshold: float, title: str, out_path: Path) -> None:
    pred = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title(title)
    plt.xlabel("Predicción")
    plt.ylabel("Real")
    plt.xticks([0.5, 1.5], ["Not_Canceled", "Canceled"])
    plt.yticks([0.5, 1.5], ["Not_Canceled", "Canceled"], rotation=0)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def extract_feature_importance(pipeline, model_label: str) -> pd.DataFrame | None:
    model = pipeline.named_steps["model"]
    prep = pipeline.named_steps["prep"]
    if not hasattr(model, "feature_importances_"):
        return None
    names = prep.get_feature_names_out()
    imp = model.feature_importances_
    df = pd.DataFrame({"feature": names, "importance": imp})
    df["model"] = model_label
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


def plot_feature_importance(df_imp: pd.DataFrame, model_label: str, out_path: Path, top_n: int = 20) -> None:
    top = df_imp.head(top_n).iloc[::-1]
    plt.figure(figsize=(8, 7))
    plt.barh(top["feature"], top["importance"])
    plt.title(f"Top {top_n} importancia de variables — {model_label}")
    plt.xlabel("Importance")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def run_shap_summary_if_available(pipeline, X_test: pd.DataFrame, winner_label: str, out_path: Path) -> bool:
    try:
        import shap  # type: ignore
    except Exception:
        return False

    model = pipeline.named_steps["model"]
    prep = pipeline.named_steps["prep"]
    if not hasattr(model, "feature_importances_"):
        return False

    X_enc = prep.transform(X_test)
    feature_names = prep.get_feature_names_out()
    sample_n = min(3000, X_enc.shape[0])
    X_sample = X_enc[:sample_n]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    if isinstance(shap_values, list):
        shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]

    plt.figure()
    shap.summary_plot(
        shap_values,
        features=X_sample,
        feature_names=feature_names,
        show=False,
        max_display=20,
    )
    plt.title(f"SHAP summary — {winner_label}")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return True


def main() -> None:
    tables_dir = OUTPUTS_DIR / "tables"
    figures_dir = OUTPUTS_DIR / "figures"
    best_params_path = tables_dir / "optuna_best_params.json"
    official_path = tables_dir / "official_test_metric_seed_ensemble.csv"
    threshold_path = tables_dir / "threshold_recommended.json"
    ensemble_probs_path = tables_dir / "test_pred_probs_seed_ensembles.csv"

    if not TRAIN_CSV.exists() or not TEST_CSV.exists():
        print("ERROR: faltan train/test.")
        sys.exit(1)
    if not best_params_path.exists():
        print(f"ERROR: no existe {best_params_path}")
        sys.exit(1)

    X_train, y_train = load_xy(TRAIN_CSV)
    X_test, y_test = load_xy(TEST_CSV)

    with open(best_params_path, "r", encoding="utf-8") as f:
        tuned = json.load(f)

    model_name_map = {"lr": "Logistic Regression", "rf": "Random Forest", "xgb": "XGBoost"}
    model_probs: dict[str, np.ndarray] = {}
    fitted_pipelines = {}

    print("=" * 60)
    print("PASO 8: Post-análisis (curvas + importancia + SHAP)")
    print("=" * 60)

    for key in ["lr", "rf", "xgb"]:
        if key not in tuned:
            continue
        label = model_name_map[key]
        pipe = build_pipeline_from_best(key, tuned[key]["best_params"])
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        model_probs[label] = probs
        fitted_pipelines[label] = pipe
        print(f"Modelo listo: {label} | AUC test={roc_auc_score(y_test, probs):.4f}")

    # Curvas comparativas
    if model_probs:
        plot_roc_curves(y_test, model_probs, figures_dir / "fig_roc_test_tuned.png")
        plot_pr_curves(y_test, model_probs, figures_dir / "fig_pr_test_tuned.png")

    # Modelo ganador y threshold de negocio
    winner_label = None
    winner_probs = None
    if official_path.exists():
        official_df = pd.read_csv(official_path)
        if not official_df.empty:
            winner_label = official_df.iloc[0]["modelo"]
            winner_probs = model_probs.get(winner_label)
    if winner_label is None and model_probs:
        winner_label = max(model_probs, key=lambda k: roc_auc_score(y_test, model_probs[k]))
        winner_probs = model_probs[winner_label]

    if winner_label is not None and winner_probs is not None:
        # Matrices de confusión: usar las mismas probabilidades que el paso 7
        # (ensamble por semillas), para que cuadren con threshold_recommended.json.
        cm_y_test = y_test
        cm_probs = winner_probs
        if ensemble_probs_path.exists():
            ens_df = pd.read_csv(ensemble_probs_path)
            if winner_label == "Random Forest":
                proba_col = "proba_rf_ensemble"
            elif winner_label == "XGBoost":
                proba_col = "proba_xgb_ensemble"
            else:
                proba_col = None
            if proba_col is not None and proba_col in ens_df.columns:
                cm_y_test = ens_df["y_true"].astype(int)
                cm_probs = ens_df[proba_col].to_numpy()
                print(f"Confusion matrices: usando {proba_col} (ensamble por semillas)")

        plot_confusion(
            cm_y_test,
            cm_probs,
            threshold=0.5,
            title=f"Matriz de confusión — {winner_label} (threshold=0.50)",
            out_path=figures_dir / "fig_confusion_threshold_050.png",
        )

        business_threshold = 0.5
        if threshold_path.exists():
            with open(threshold_path, "r", encoding="utf-8") as f:
                t_payload = json.load(f)
            business_threshold = float(t_payload.get("recommended", {}).get("threshold", 0.5))

        plot_confusion(
            cm_y_test,
            cm_probs,
            threshold=business_threshold,
            title=f"Matriz de confusión — {winner_label} (threshold={business_threshold:.2f})",
            out_path=figures_dir / "fig_confusion_threshold_business.png",
        )

    # Importancia de variables (RF/XGB)
    importances = []
    for label in ["Random Forest", "XGBoost"]:
        pipe = fitted_pipelines.get(label)
        if pipe is None:
            continue
        df_imp = extract_feature_importance(pipe, label)
        if df_imp is None:
            continue
        importances.append(df_imp)
        plot_feature_importance(df_imp, label, figures_dir / f"fig_importance_{label.replace(' ', '_').lower()}.png")

    if importances:
        imp_all = pd.concat(importances, ignore_index=True)
        imp_all.to_csv(tables_dir / "feature_importance_tuned_models.csv", index=False)

    # SHAP del ganador (si aplica y si paquete disponible)
    shap_ok = False
    if winner_label in ("Random Forest", "XGBoost"):
        winner_pipe = fitted_pipelines.get(winner_label)
        if winner_pipe is not None:
            shap_ok = run_shap_summary_if_available(
                winner_pipe,
                X_test,
                winner_label=winner_label,
                out_path=figures_dir / "fig_shap_summary_winner.png",
            )

    # Reporte breve
    report = {
        "winner_model": winner_label,
        "plots_generated": [
            "fig_roc_test_tuned.png",
            "fig_pr_test_tuned.png",
            "fig_confusion_threshold_050.png",
            "fig_confusion_threshold_business.png",
            "fig_importance_random_forest.png",
            "fig_importance_xgboost.png",
            "fig_shap_summary_winner.png" if shap_ok else "SHAP no generado",
        ],
        "shap_generated": shap_ok,
    }
    with open(tables_dir / "post_analysis_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\nGenerado:")
    print(f"  - {figures_dir / 'fig_roc_test_tuned.png'}")
    print(f"  - {figures_dir / 'fig_pr_test_tuned.png'}")
    print(f"  - {figures_dir / 'fig_confusion_threshold_050.png'}")
    print(f"  - {figures_dir / 'fig_confusion_threshold_business.png'}")
    print(f"  - {tables_dir / 'feature_importance_tuned_models.csv'} (si RF/XGB disponibles)")
    print(f"  - {figures_dir / 'fig_shap_summary_winner.png'} (si shap disponible)")
    print(f"  - {tables_dir / 'post_analysis_report.json'}")


if __name__ == "__main__":
    main()

