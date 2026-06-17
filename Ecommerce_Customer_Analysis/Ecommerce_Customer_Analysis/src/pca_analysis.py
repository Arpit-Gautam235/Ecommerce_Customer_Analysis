"""
pca_analysis.py
---------------
Applies PCA to the scaled feature matrix and produces diagnostic plots.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from pathlib import Path

PLOT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

PALETTE = {
    "primary":   "#1E3A5F",
    "secondary": "#2E86AB",
    "accent":    "#F18F01",
    "light":     "#A8DADC",
    "bg":        "#F7F9FC",
}


def fit_pca(X_scaled: np.ndarray, n_components: int | None = None) -> tuple:
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    return pca, X_pca


def plot_scree(pca: PCA, save: bool = True) -> None:
    ev = pca.explained_variance_ratio_
    cum_ev = np.cumsum(ev)
    n = len(ev)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=PALETTE["bg"])
    fig.suptitle("PCA – Explained Variance Analysis", fontsize=16,
                 fontweight="bold", color=PALETTE["primary"], y=1.02)

    # Individual
    ax1 = axes[0]
    bars = ax1.bar(range(1, n + 1), ev * 100,
                   color=PALETTE["secondary"], edgecolor="white", linewidth=0.5)
    ax1.set_xlabel("Principal Component", fontsize=12)
    ax1.set_ylabel("Explained Variance (%)", fontsize=12)
    ax1.set_title("Individual Explained Variance", fontsize=13,
                  color=PALETTE["primary"], pad=10)
    ax1.set_facecolor(PALETTE["bg"])
    for bar in bars[:3]:
        bar.set_color(PALETTE["accent"])
    for bar, val in zip(bars, ev * 100):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                 f"{val:.1f}%", ha="center", va="bottom", fontsize=8,
                 color=PALETTE["primary"])
    ax1.set_xticks(range(1, n + 1))

    # Cumulative
    ax2 = axes[1]
    ax2.plot(range(1, n + 1), cum_ev * 100, "o-",
             color=PALETTE["primary"], linewidth=2.5, markersize=7)
    ax2.axhline(80, color=PALETTE["accent"], linestyle="--",
                linewidth=1.5, label="80% threshold")
    ax2.axhline(95, color="crimson", linestyle=":", linewidth=1.5,
                label="95% threshold")
    ax2.fill_between(range(1, n + 1), cum_ev * 100, alpha=0.15,
                     color=PALETTE["secondary"])
    ax2.set_xlabel("Number of Components", fontsize=12)
    ax2.set_ylabel("Cumulative Explained Variance (%)", fontsize=12)
    ax2.set_title("Cumulative Explained Variance", fontsize=13,
                  color=PALETTE["primary"], pad=10)
    ax2.set_facecolor(PALETTE["bg"])
    ax2.legend(fontsize=10)
    ax2.set_xticks(range(1, n + 1))
    ax2.set_ylim(0, 105)

    plt.tight_layout()
    if save:
        path = PLOT_DIR / "pca_scree_plot.png"
        plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
        print(f"   Saved → {path}")
    plt.close()


def plot_loading_heatmap(pca: PCA, feature_names: list,
                         n_components: int = 5, save: bool = True) -> None:
    loadings = pd.DataFrame(
        pca.components_[:n_components].T,
        index=feature_names,
        columns=[f"PC{i+1}" for i in range(n_components)]
    )

    fig, ax = plt.subplots(figsize=(10, 8), facecolor=PALETTE["bg"])
    sns.heatmap(
        loadings, annot=True, fmt=".2f", cmap="RdBu_r",
        center=0, linewidths=0.5, linecolor="white",
        annot_kws={"size": 8}, ax=ax, cbar_kws={"shrink": 0.8}
    )
    ax.set_title("PCA Feature Loadings (first 5 PCs)",
                 fontsize=14, fontweight="bold", color=PALETTE["primary"], pad=12)
    ax.set_xlabel("Principal Components", fontsize=11)
    ax.set_ylabel("Features", fontsize=11)
    plt.tight_layout()

    if save:
        path = PLOT_DIR / "pca_loadings_heatmap.png"
        plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
        print(f"   Saved → {path}")
    plt.close()


def plot_biplot(pca: PCA, X_pca: np.ndarray,
                feature_names: list, save: bool = True) -> None:
    """2-D biplot: first two PCs + feature vectors."""
    fig, ax = plt.subplots(figsize=(12, 8), facecolor=PALETTE["bg"])

    # Scatter (sample)
    ax.scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.35, s=20,
               color=PALETTE["secondary"], edgecolors="none", label="Customers")

    # Feature vectors
    scale = 3.5
    for j, feat in enumerate(feature_names):
        ax.annotate("", xy=(pca.components_[0, j] * scale,
                            pca.components_[1, j] * scale),
                    xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color=PALETTE["accent"],
                                   lw=1.6))
        ax.text(pca.components_[0, j] * scale * 1.12,
                pca.components_[1, j] * scale * 1.12,
                feat.replace("_", "\n"), fontsize=7.5, ha="center",
                va="center", color=PALETTE["primary"])

    ev = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1  ({ev[0]*100:.1f}% variance)", fontsize=12)
    ax.set_ylabel(f"PC2  ({ev[1]*100:.1f}% variance)", fontsize=12)
    ax.set_title("PCA Biplot – Customers & Feature Vectors",
                 fontsize=14, fontweight="bold", color=PALETTE["primary"])
    ax.axhline(0, color="grey", lw=0.5, alpha=0.5)
    ax.axvline(0, color="grey", lw=0.5, alpha=0.5)
    ax.set_facecolor(PALETTE["bg"])
    plt.tight_layout()

    if save:
        path = PLOT_DIR / "pca_biplot.png"
        plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
        print(f"   Saved → {path}")
    plt.close()


# ── allow direct import of DataFrame helper ──────────────────────────────────
try:
    import pandas as pd
except ImportError:
    pass


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from generate_dataset import generate_dataset
    from preprocessing import preprocess
    from pathlib import Path

    data_path = Path(__file__).parent.parent / "data" / "ecommerce_customers.csv"
    if not data_path.exists():
        generate_dataset().to_csv(data_path, index=False)

    df, X_scaled, scaler, feat_cols = preprocess(str(data_path))

    pca_full, X_pca_full = fit_pca(X_scaled)
    print("\nExplained variance ratios:")
    for i, ev in enumerate(pca_full.explained_variance_ratio_):
        print(f"  PC{i+1}: {ev*100:.2f}%")

    plot_scree(pca_full)
    plot_loading_heatmap(pca_full, feat_cols)
    plot_biplot(pca_full, X_pca_full, feat_cols)
    print("\nPCA plots saved.")
