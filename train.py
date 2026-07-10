"""
train.py
--------
Train multiple classifiers on the HumanVsAI-2026 dataset,
evaluate with cross-validation, persist the best model, and
produce a full evaluation report.

Usage:
    python src/train.py
"""

import os
import json
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    cross_validate,
    train_test_split,
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer

warnings.filterwarnings("ignore")

# ── repo-relative paths ──────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH   = os.path.join(ROOT, "data", "HumanVsAI-2026.csv")
MODELS_DIR  = os.path.join(ROOT, "models")
ASSETS_DIR  = os.path.join(ROOT, "assets")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(ASSETS_DIR, exist_ok=True)

from preprocessing import build_features  # noqa: E402 (local import after path setup)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data():
    df = pd.read_csv(DATA_PATH)
    X_feats = build_features(df)
    X_text  = df["text"]
    y       = (df["label"] == "AI").astype(int)
    return df, X_feats, X_text, y


# ---------------------------------------------------------------------------
# Model zoo
# ---------------------------------------------------------------------------

def get_models():
    """
    Returns a dict of name → sklearn Pipeline.
    Each pipeline includes optional scaling and a classifier.
    """
    models = {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
        ]),
        "RandomForest": Pipeline([
            ("clf", RandomForestClassifier(
                n_estimators=200, max_depth=10, min_samples_leaf=2,
                random_state=42, n_jobs=-1,
            )),
        ]),
        "GradientBoosting": Pipeline([
            ("clf", GradientBoostingClassifier(
                n_estimators=200, learning_rate=0.05,
                max_depth=4, random_state=42,
            )),
        ]),
        "LinearSVC": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    CalibratedClassifierCV(
                LinearSVC(C=1.0, max_iter=2000), cv=3,
            )),
        ]),
    }
    return models


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def evaluate_models(models: dict, X, y, cv: int = 5):
    """Cross-validate all models; return summary DataFrame."""
    skf     = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    records = []

    for name, pipe in models.items():
        print(f"  Evaluating {name} …", flush=True)
        cv_res = cross_validate(
            pipe, X, y, cv=skf,
            scoring=["accuracy", "f1", "roc_auc"],
            return_train_score=False,
        )
        records.append({
            "Model":    name,
            "Accuracy": cv_res["test_accuracy"].mean(),
            "Acc_std":  cv_res["test_accuracy"].std(),
            "F1":       cv_res["test_f1"].mean(),
            "ROC_AUC":  cv_res["test_roc_auc"].mean(),
        })
        print(
            f"    Acc={records[-1]['Accuracy']:.4f} ± {records[-1]['Acc_std']:.4f}  "
            f"F1={records[-1]['F1']:.4f}  AUC={records[-1]['ROC_AUC']:.4f}"
        )

    return pd.DataFrame(records).sort_values("ROC_AUC", ascending=False)


def plot_confusion_matrix(y_true, y_pred, model_name: str, save_path: str):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Human", "AI"],
        yticklabels=["Human", "AI"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {model_name}")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_roc_curves(models: dict, X_test, y_test, save_path: str):
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["#2196F3", "#4CAF50", "#FF5722", "#9C27B0"]

    for (name, pipe), color in zip(models.items(), colors):
        y_prob = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", color=color, lw=2)

    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — All Models")
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_feature_importance(model, feature_names: list, save_path: str):
    """Works for RandomForest / GradientBoosting (tree-based models)."""
    clf = model.named_steps.get("clf")
    if clf is None or not hasattr(clf, "feature_importances_"):
        return
    importances = clf.feature_importances_
    idx = np.argsort(importances)[::-1]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#2196F3" if i < 5 else "#90CAF9" for i in range(len(feature_names))]
    ax.bar(range(len(feature_names)), importances[idx], color=colors, edgecolor="white")
    ax.set_xticks(range(len(feature_names)))
    ax.set_xticklabels([feature_names[i] for i in idx], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Importance")
    ax.set_title("Feature Importances — GradientBoosting")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_model_comparison(summary_df: pd.DataFrame, save_path: str):
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(summary_df))
    width = 0.25
    ax.bar(x - width, summary_df["Accuracy"], width, label="Accuracy", color="#2196F3")
    ax.bar(x,         summary_df["F1"],       width, label="F1 Score", color="#4CAF50")
    ax.bar(x + width, summary_df["ROC_AUC"],  width, label="ROC AUC",  color="#FF5722")
    ax.set_xticks(x)
    ax.set_xticklabels(summary_df["Model"], rotation=15, ha="right")
    ax.set_ylim(0.95, 1.01)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison (5-fold CV)")
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# Main training script
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("  Human vs AI Text Classifier — Training Pipeline")
    print("=" * 60)

    # 1. Load data
    print("\n[1/5] Loading data …")
    df, X_feats, X_text, y = load_data()
    print(f"      {len(df)} samples | AI: {y.sum()} | Human: {(1-y).sum()}")

    # 2. Cross-validate all models
    print("\n[2/5] Cross-validating models (5-fold) …")
    models = get_models()
    summary = evaluate_models(models, X_feats, y)
    print("\n  Summary (sorted by ROC AUC):")
    print(summary.to_string(index=False))

    # 3. Hold-out evaluation of best model
    best_name = summary.iloc[0]["Model"]
    print(f"\n[3/5] Hold-out evaluation of best model: {best_name}")
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_feats, y, test_size=0.2, stratify=y, random_state=42
    )
    best_model = models[best_name]
    best_model.fit(X_tr, y_tr)
    y_pred = best_model.predict(X_te)
    y_prob = best_model.predict_proba(X_te)[:, 1]

    print("\n  Classification Report:")
    print(classification_report(y_te, y_pred, target_names=["Human", "AI"]))

    # 4. Save plots
    print("[4/5] Saving evaluation plots …")
    plot_confusion_matrix(
        y_te, y_pred, best_name,
        os.path.join(ASSETS_DIR, "confusion_matrix.png"),
    )

    # Fit all models on train split for ROC plot
    for name, pipe in models.items():
        pipe.fit(X_tr, y_tr)
    plot_roc_curves(
        models, X_te, y_te,
        os.path.join(ASSETS_DIR, "roc_curves.png"),
    )
    plot_model_comparison(
        summary,
        os.path.join(ASSETS_DIR, "model_comparison.png"),
    )
    from preprocessing import FEATURE_NAMES
    plot_feature_importance(
        models["GradientBoosting"], FEATURE_NAMES,
        os.path.join(ASSETS_DIR, "feature_importance.png"),
    )

    # 5. Persist best model and metadata
    print("[5/5] Saving model …")
    best_model.fit(X_feats, y)   # retrain on full data
    model_path = os.path.join(MODELS_DIR, "best_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(best_model, f)

    meta = {
        "best_model": best_name,
        "accuracy":   float(summary.iloc[0]["Accuracy"]),
        "f1":         float(summary.iloc[0]["F1"]),
        "roc_auc":    float(summary.iloc[0]["ROC_AUC"]),
        "n_samples":  int(len(df)),
        "n_features": len(X_feats.columns),
        "feature_names": list(X_feats.columns),
    }
    with open(os.path.join(MODELS_DIR, "model_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n  ✓ Model saved to {model_path}")
    print(f"  ✓ Best: {best_name} | Acc={meta['accuracy']:.4f} | AUC={meta['roc_auc']:.4f}")
    print("\nDone.")


if __name__ == "__main__":
    main()
