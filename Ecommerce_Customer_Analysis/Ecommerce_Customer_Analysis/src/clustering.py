"""
clustering.py
-------------
Elbow method, Silhouette analysis, K-Means clustering,
cluster profiling and business label assignment.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples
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

CLUSTER_COLORS = ["#E63946", "#2E86AB", "#2DC653", "#F18F01"]

BUSINESS_LABELS = {
    0: "💸 Budget Shoppers",
    1: "🛒 Occasional Buyers",
    2: "⭐ Regular Mid-Spenders",
    3: "👑 Premium Loyalists",
}


# ── Optimal K selection ───────────────────────────────────────────────────────

def elbow_method(X_pca: np.ndarray, k_range=range(2, 11),
                 save: bool = True) -> None:
    inertias = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_pca)
        inertias.append(km.inertia_)

    fig, ax = plt.subplots(figsize=(9, 5), facecolor=PALETTE["bg"])
    ax.plot(list(k_range), inertias, "o-", color=PALETTE["primary"],
            linewidth=2.5, markersize=8)
    ax.fill_between(list(k_range), inertias, alpha=0.12,
                    color=PALETTE["secondary"])
    ax.axvline(4, color=PALETTE["accent"], linestyle="--",
               linewidth=2, label="Optimal K = 4")
    ax.set_xlabel("Number of Clusters (K)", fontsize=12)
    ax.set_ylabel("Inertia (WCSS)", fontsize=12)
    ax.set_title("Elbow Method – Optimal Number of Clusters",
                 fontsize=14, fontweight="bold", color=PALETTE["primary"])
    ax.set_facecolor(PALETTE["bg"])
    ax.legend(fontsize=11)
    plt.tight_layout()
    if save:
        p = PLOT_DIR / "elbow_method.png"
        plt.savefig(p, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
        print(f"   Saved → {p}")
    plt.close()
    return inertias


def silhouette_analysis(X_pca: np.ndarray, k_range=range(2, 9),
                        save: bool = True) -> dict:
    scores = {}
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_pca)
        scores[k] = silhouette_score(X_pca, labels)
        print(f"   K={k}  Silhouette={scores[k]:.4f}")

    fig, ax = plt.subplots(figsize=(9, 5), facecolor=PALETTE["bg"])
    ax.plot(list(scores.keys()), list(scores.values()),
            "s-", color=PALETTE["secondary"], linewidth=2.5, markersize=9)
    best_k = max(scores, key=scores.get)
    ax.axvline(best_k, color=PALETTE["accent"], linestyle="--",
               linewidth=2, label=f"Best K = {best_k}  ({scores[best_k]:.3f})")
    ax.set_xlabel("Number of Clusters (K)", fontsize=12)
    ax.set_ylabel("Silhouette Score", fontsize=12)
    ax.set_title("Silhouette Score vs Number of Clusters",
                 fontsize=14, fontweight="bold", color=PALETTE["primary"])
    ax.set_facecolor(PALETTE["bg"])
    ax.legend(fontsize=11)
    plt.tight_layout()
    if save:
        p = PLOT_DIR / "silhouette_scores.png"
        plt.savefig(p, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
        print(f"   Saved → {p}")
    plt.close()
    return scores


def plot_silhouette_diagram(X_pca: np.ndarray, labels: np.ndarray,
                            k: int = 4, save: bool = True) -> None:
    sil_vals = silhouette_samples(X_pca, labels)
    avg_score = sil_vals.mean()

    fig, ax = plt.subplots(figsize=(10, 6), facecolor=PALETTE["bg"])
    y_lower = 10
    for i in range(k):
        vals = np.sort(sil_vals[labels == i])
        size = vals.shape[0]
        y_upper = y_lower + size
        ax.fill_betweenx(np.arange(y_lower, y_upper), 0, vals,
                         facecolor=CLUSTER_COLORS[i], edgecolor=CLUSTER_COLORS[i],
                         alpha=0.8, label=BUSINESS_LABELS[i])
        y_lower = y_upper + 10

    ax.axvline(avg_score, color="black", linestyle="--", linewidth=1.5,
               label=f"Avg. Silhouette = {avg_score:.3f}")
    ax.set_xlabel("Silhouette Coefficient", fontsize=12)
    ax.set_ylabel("Cluster", fontsize=12)
    ax.set_title("Silhouette Plot by Cluster (K=4)",
                 fontsize=14, fontweight="bold", color=PALETTE["primary"])
    ax.set_facecolor(PALETTE["bg"])
    ax.legend(fontsize=9, loc="upper right")
    plt.tight_layout()
    if save:
        p = PLOT_DIR / "silhouette_diagram.png"
        plt.savefig(p, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
        print(f"   Saved → {p}")
    plt.close()


# ── K-Means fit ───────────────────────────────────────────────────────────────

def fit_kmeans(X_pca: np.ndarray, k: int = 4) -> tuple:
    km = KMeans(n_clusters=k, random_state=42, n_init=15, max_iter=500)
    labels = km.fit_predict(X_pca)
    score = silhouette_score(X_pca, labels)
    print(f"\n   K-Means (K={k})  Silhouette Score = {score:.4f}")
    return km, labels


def remap_clusters(df: pd.DataFrame, labels: np.ndarray) -> np.ndarray:
    """Remap cluster IDs so they match archetype order (ascending Total_Spending)."""
    df = df.copy()
    df["_raw_cluster"] = labels
    order = (df.groupby("_raw_cluster")["Total_Spending"]
               .mean()
               .sort_values()
               .index.tolist())
    remap = {old: new for new, old in enumerate(order)}
    return np.array([remap[l] for l in labels])
