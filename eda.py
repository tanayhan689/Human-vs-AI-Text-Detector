"""
eda.py
------
Exploratory Data Analysis for HumanVsAI-2026.
Run standalone to regenerate all EDA figures in assets/.

Usage:
    python src/eda.py
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

DATA_PATH  = os.path.join(ROOT, "data", "HumanVsAI-2026.csv")
ASSETS_DIR = os.path.join(ROOT, "assets")
os.makedirs(ASSETS_DIR, exist_ok=True)

from preprocessing import build_features  # noqa

PALETTE = {"Human": "#2196F3", "AI": "#FF5722"}


# ---------------------------------------------------------------------------
# Individual plot functions
# ---------------------------------------------------------------------------

def plot_label_distribution(df, save_path):
    counts = df["label"].value_counts()
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(counts.index, counts.values,
                  color=[PALETTE[l] for l in counts.index], edgecolor="white", width=0.5)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10,
                str(val), ha="center", va="bottom", fontweight="bold")
    ax.set_title("Class Distribution", fontsize=13)
    ax.set_ylabel("Count")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_complexity_distribution(df, save_path):
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, grp in df.groupby("label"):
        ax.hist(grp["complexity_score"], bins=30, alpha=0.65,
                label=label, color=PALETTE[label], edgecolor="white")
    ax.set_xlabel("Complexity Score")
    ax.set_ylabel("Count")
    ax.set_title("Complexity Score Distribution by Class")
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_source_breakdown(df, save_path):
    ct = df.groupby(["source", "label"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 4))
    ct.plot(kind="bar", ax=ax, color=[PALETTE["Human"], PALETTE["AI"]],
            edgecolor="white", width=0.7)
    ax.set_title("Label Distribution per Source")
    ax.set_xlabel("Source")
    ax.set_ylabel("Count")
    ax.legend(title="Label")
    plt.xticks(rotation=30, ha="right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_feature_boxplots(df, save_path):
    feats = build_features(df)
    feats["label"] = df["label"].values

    numeric_cols = [
        "complexity_score", "grammar_errors_count", "sentence_length",
        "avg_word_length", "lexical_diversity", "ai_phrase_count",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    axes = axes.flatten()
    for ax, col in zip(axes, numeric_cols):
        data_h = feats.loc[feats["label"] == "Human", col]
        data_a = feats.loc[feats["label"] == "AI", col]
        bp = ax.boxplot(
            [data_h, data_a],
            patch_artist=True,
            labels=["Human", "AI"],
            medianprops=dict(color="black", linewidth=2),
        )
        bp["boxes"][0].set_facecolor(PALETTE["Human"])
        bp["boxes"][1].set_facecolor(PALETTE["AI"])
        for patch in bp["boxes"]:
            patch.set_alpha(0.7)
        ax.set_title(col.replace("_", " ").title(), fontsize=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.suptitle("Feature Distributions: Human vs AI", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_correlation_heatmap(df, save_path):
    feats = build_features(df)
    feats["is_ai"] = (df["label"] == "AI").astype(int)
    corr = feats.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
        center=0, linewidths=0.5, ax=ax, annot_kws={"size": 7},
    )
    ax.set_title("Feature Correlation Matrix", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_pca_scatter(df, save_path):
    feats = build_features(df)
    X_scaled = StandardScaler().fit_transform(feats)
    pcs = PCA(n_components=2, random_state=42).fit_transform(X_scaled)

    fig, ax = plt.subplots(figsize=(7, 5))
    for label in ["Human", "AI"]:
        mask = df["label"].values == label
        ax.scatter(pcs[mask, 0], pcs[mask, 1],
                   c=PALETTE[label], alpha=0.35, s=12, label=label)
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.set_title("PCA Projection of Engineered Features")
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_all():
    print("Running EDA …")
    df = pd.read_csv(DATA_PATH)

    tasks = [
        ("label_distribution.png",   plot_label_distribution),
        ("complexity_distribution.png", plot_complexity_distribution),
        ("source_breakdown.png",      plot_source_breakdown),
        ("feature_boxplots.png",      plot_feature_boxplots),
        ("correlation_heatmap.png",   plot_correlation_heatmap),
        ("pca_scatter.png",           plot_pca_scatter),
    ]

    for filename, fn in tasks:
        path = os.path.join(ASSETS_DIR, filename)
        fn(df, path)
        print(f"  ✓ {filename}")

    print("EDA complete.")


if __name__ == "__main__":
    run_all()
