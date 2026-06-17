"""
visualization.py
----------------
All EDA and post-clustering visualizations.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import pandas as pd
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

NUMERIC_COLS = [
    "Age", "Annual_Income", "Spending_Score",
    "Purchase_Frequency", "Average_Order_Value",
    "Total_Spending", "Website_Visits_Per_Month",
    "Days_Since_Last_Purchase", "Product_Return_Rate",
]


def _save(fig, name: str) -> None:
    p = PLOT_DIR / name
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    print(f"   Saved → {p}")
    plt.close(fig)


# ── EDA Plots ─────────────────────────────────────────────────────────────────

def plot_distributions(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(16, 12), facecolor=PALETTE["bg"])
    fig.suptitle("Feature Distributions", fontsize=16, fontweight="bold",
                 color=PALETTE["primary"], y=1.01)
    axes = axes.flatten()
    for ax, col in zip(axes, NUMERIC_COLS):
        ax.hist(df[col].dropna(), bins=30, color=PALETTE["secondary"],
                edgecolor="white", alpha=0.85)
        ax.axvline(df[col].median(), color=PALETTE["accent"],
                   linestyle="--", linewidth=1.8, label="Median")
        ax.set_title(col.replace("_", " "), fontsize=11,
                     color=PALETTE["primary"])
        ax.set_facecolor(PALETTE["bg"])
        ax.legend(fontsize=8)
    plt.tight_layout()
    _save(fig, "eda_distributions.png")


def plot_categorical(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor=PALETTE["bg"])

    # Gender
    gender_counts = df["Gender"].value_counts()
    axes[0].pie(gender_counts, labels=gender_counts.index,
                autopct="%1.1f%%", startangle=90,
                colors=[PALETTE["secondary"], PALETTE["accent"], PALETTE["light"]],
                wedgeprops={"edgecolor": "white", "linewidth": 2})
    axes[0].set_title("Gender Distribution", fontsize=13,
                       fontweight="bold", color=PALETTE["primary"])

    # Membership
    membership_order = ["Basic", "Silver", "Gold", "Premium"]
    counts = df["Membership_Status"].value_counts().reindex(membership_order)
    bars = axes[1].bar(membership_order, counts,
                       color=[PALETTE["light"], PALETTE["secondary"],
                              PALETTE["accent"], PALETTE["primary"]],
                       edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, counts):
        axes[1].text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 5, str(val),
                     ha="center", va="bottom", fontsize=11, fontweight="bold",
                     color=PALETTE["primary"])
    axes[1].set_title("Membership Status Distribution", fontsize=13,
                       fontweight="bold", color=PALETTE["primary"])
    axes[1].set_ylabel("Count", fontsize=11)
    axes[1].set_facecolor(PALETTE["bg"])
    plt.tight_layout()
    _save(fig, "eda_categorical.png")


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    corr = df[NUMERIC_COLS].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(12, 9), facecolor=PALETTE["bg"])
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, linewidths=0.5, linecolor="white",
                ax=ax, cbar_kws={"shrink": 0.8}, annot_kws={"size": 8})
    ax.set_title("Correlation Heatmap – Numerical Features",
                 fontsize=14, fontweight="bold", color=PALETTE["primary"], pad=12)
    plt.tight_layout()
    _save(fig, "eda_correlation_heatmap.png")


def plot_boxplots(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(16, 12), facecolor=PALETTE["bg"])
    fig.suptitle("Box Plots – Outlier Detection", fontsize=16,
                 fontweight="bold", color=PALETTE["primary"], y=1.01)
    axes = axes.flatten()
    for ax, col in zip(axes, NUMERIC_COLS):
        ax.boxplot(df[col].dropna(), patch_artist=True,
                   boxprops=dict(facecolor=PALETTE["light"], color=PALETTE["primary"]),
                   medianprops=dict(color=PALETTE["accent"], linewidth=2.5),
                   whiskerprops=dict(color=PALETTE["primary"]),
                   capprops=dict(color=PALETTE["primary"]),
                   flierprops=dict(marker="o", color=PALETTE["accent"],
                                   markersize=4, alpha=0.6))
        ax.set_title(col.replace("_", " "), fontsize=10,
                     color=PALETTE["primary"])
        ax.set_facecolor(PALETTE["bg"])
    plt.tight_layout()
    _save(fig, "eda_boxplots.png")


def plot_pairplot_key_features(df: pd.DataFrame) -> None:
    cols = ["Annual_Income", "Spending_Score",
            "Purchase_Frequency", "Total_Spending"]
    g = sns.pairplot(df[cols].dropna(), diag_kind="kde", plot_kws={"alpha": 0.4},
                     diag_kws={"color": PALETTE["secondary"]})
    g.fig.suptitle("Pairplot – Key Business Features",
                   fontsize=14, fontweight="bold", y=1.02,
                   color=PALETTE["primary"])
    _save(g.fig, "eda_pairplot.png")


# ── Cluster Visualizations ────────────────────────────────────────────────────

def plot_cluster_scatter(X_pca: np.ndarray, labels: np.ndarray,
                         pca, save: bool = True) -> None:
    ev = pca.explained_variance_ratio_
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), facecolor=PALETTE["bg"])
    fig.suptitle("K-Means Customer Segments in PCA Space",
                 fontsize=15, fontweight="bold", color=PALETTE["primary"])

    for ax, (pc_x, pc_y) in zip(axes, [(0, 1), (1, 2)]):
        for k in range(4):
            mask = labels == k
            ax.scatter(X_pca[mask, pc_x], X_pca[mask, pc_y],
                       c=CLUSTER_COLORS[k], alpha=0.55, s=25, edgecolors="none",
                       label=BUSINESS_LABELS[k])
        ax.set_xlabel(f"PC{pc_x+1} ({ev[pc_x]*100:.1f}%)", fontsize=11)
        ax.set_ylabel(f"PC{pc_y+1} ({ev[pc_y]*100:.1f}%)", fontsize=11)
        ax.set_title(f"PC{pc_x+1} vs PC{pc_y+1}", fontsize=12,
                     color=PALETTE["primary"])
        ax.set_facecolor(PALETTE["bg"])
        ax.legend(fontsize=8, markerscale=1.5)

    plt.tight_layout()
    if save:
        _save(fig, "cluster_scatter_pca.png")


def plot_cluster_profiles(df: pd.DataFrame) -> None:
    """Radar + bar charts showing mean feature values per cluster."""
    profile_cols = ["Annual_Income", "Spending_Score", "Purchase_Frequency",
                    "Total_Spending", "Website_Visits_Per_Month",
                    "Days_Since_Last_Purchase", "Product_Return_Rate"]

    profile = df.groupby("Cluster_Label")[profile_cols].mean()

    # Normalise to 0-1 for radar
    norm = (profile - profile.min()) / (profile.max() - profile.min())
    cats = profile_cols
    N = len(cats)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), subplot_kw=dict(polar=True),
                             facecolor=PALETTE["bg"])
    fig.suptitle("Cluster Radar Profiles", fontsize=15,
                 fontweight="bold", color=PALETTE["primary"])
    axes = axes.flatten()

    for idx, (ax, label) in enumerate(zip(axes, BUSINESS_LABELS.values())):
        values = norm.iloc[idx].tolist() + norm.iloc[idx].tolist()[:1]
        ax.plot(angles, values, color=CLUSTER_COLORS[idx], linewidth=2)
        ax.fill(angles, values, color=CLUSTER_COLORS[idx], alpha=0.25)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([c.replace("_", "\n") for c in cats], size=7.5)
        ax.set_yticks([])
        ax.set_title(label, size=11, fontweight="bold", pad=15,
                     color=CLUSTER_COLORS[idx])

    plt.tight_layout()
    _save(fig, "cluster_radar_profiles.png")


def plot_cluster_distributions(df: pd.DataFrame) -> None:
    """Box plots of key metrics by cluster."""
    key_metrics = ["Annual_Income", "Total_Spending",
                   "Purchase_Frequency", "Spending_Score"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), facecolor=PALETTE["bg"])
    fig.suptitle("Key Metrics Distribution by Customer Segment",
                 fontsize=15, fontweight="bold", color=PALETTE["primary"])
    axes = axes.flatten()

    for ax, col in zip(axes, key_metrics):
        data_by_cluster = [df[df["Cluster"] == k][col].dropna().values
                           for k in range(4)]
        bp = ax.boxplot(data_by_cluster, patch_artist=True,
                        medianprops=dict(linewidth=2.5, color="white"))
        for patch, color in zip(bp["boxes"], CLUSTER_COLORS):
            patch.set_facecolor(color)
            patch.set_alpha(0.8)
        ax.set_xticklabels([f"C{k}\n{BUSINESS_LABELS[k].split()[0]}"
                            for k in range(4)], fontsize=9)
        ax.set_title(col.replace("_", " "), fontsize=12,
                     fontweight="bold", color=PALETTE["primary"])
        ax.set_facecolor(PALETTE["bg"])

    plt.tight_layout()
    _save(fig, "cluster_distributions.png")


def plot_cluster_size(df: pd.DataFrame) -> None:
    counts = df["Cluster_Label"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(9, 5), facecolor=PALETTE["bg"])
    bars = ax.bar(counts.index, counts.values,
                  color=CLUSTER_COLORS, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 4, f"{val}\n({val/len(df)*100:.1f}%)",
                ha="center", va="bottom", fontsize=10,
                fontweight="bold", color=PALETTE["primary"])
    ax.set_title("Customer Segment Sizes",
                 fontsize=14, fontweight="bold", color=PALETTE["primary"])
    ax.set_xlabel("Segment", fontsize=11)
    ax.set_ylabel("Number of Customers", fontsize=11)
    ax.set_facecolor(PALETTE["bg"])
    plt.tight_layout()
    _save(fig, "cluster_sizes.png")


def plot_membership_by_cluster(df: pd.DataFrame) -> None:
    ct = pd.crosstab(df["Cluster_Label"], df["Membership_Status"],
                     normalize="index") * 100
    ct = ct.reindex(columns=["Basic", "Silver", "Gold", "Premium"])

    fig, ax = plt.subplots(figsize=(11, 6), facecolor=PALETTE["bg"])
    ct.plot(kind="bar", stacked=True, ax=ax,
            color=[PALETTE["light"], PALETTE["secondary"],
                   PALETTE["accent"], PALETTE["primary"]],
            edgecolor="white", linewidth=0.8)
    ax.set_title("Membership Status Composition per Segment",
                 fontsize=14, fontweight="bold", color=PALETTE["primary"])
    ax.set_xlabel("Customer Segment", fontsize=11)
    ax.set_ylabel("Percentage (%)", fontsize=11)
    ax.set_facecolor(PALETTE["bg"])
    ax.legend(title="Membership", bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.xticks(rotation=15)
    plt.tight_layout()
    _save(fig, "cluster_membership_composition.png")
