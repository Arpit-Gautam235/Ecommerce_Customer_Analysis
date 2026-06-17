"""
run_analysis.py
---------------
End-to-end pipeline:
  1. Generate dataset
  2. Preprocess
  3. EDA visualizations
  4. PCA
  5. Elbow + Silhouette
  6. K-Means (K=4)
  7. Cluster profiling & visualizations
  8. Save enriched CSV
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from generate_dataset import generate_dataset
from preprocessing import preprocess
from pca_analysis import fit_pca, plot_scree, plot_loading_heatmap, plot_biplot
from clustering import (elbow_method, silhouette_analysis,
                        plot_silhouette_diagram, fit_kmeans, remap_clusters)
from visualization import (plot_distributions, plot_categorical,
                            plot_correlation_heatmap, plot_boxplots,
                            plot_pairplot_key_features, plot_cluster_scatter,
                            plot_cluster_profiles, plot_cluster_distributions,
                            plot_cluster_size, plot_membership_by_cluster,
                            BUSINESS_LABELS)

DATA_PATH  = ROOT / "data" / "ecommerce_customers.csv"
OUT_PATH   = ROOT / "outputs" / "ecommerce_customers_clustered.csv"

# ── STEP 1: Generate dataset ──────────────────────────────────────────────────
print("\n" + "="*55)
print("  E-COMMERCE CUSTOMER ANALYSIS")
print("  PCA + K-Means Clustering")
print("="*55)

DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
print("\n[1/8] Generating synthetic dataset …")
df_raw = generate_dataset()
df_raw.to_csv(DATA_PATH, index=False)
print(f"      {len(df_raw)} records saved to {DATA_PATH.name}")

# ── STEP 2: Preprocess ────────────────────────────────────────────────────────
print("\n[2/8] Preprocessing …")
df, X_scaled, scaler, feat_cols = preprocess(str(DATA_PATH))

# ── STEP 3: EDA ───────────────────────────────────────────────────────────────
print("\n[3/8] EDA visualizations …")
plot_distributions(df)
plot_categorical(df)
plot_correlation_heatmap(df)
plot_boxplots(df)
plot_pairplot_key_features(df)

# ── STEP 4: PCA ───────────────────────────────────────────────────────────────
print("\n[4/8] Principal Component Analysis …")
pca_full, X_pca_full = fit_pca(X_scaled)
print("\n  Explained Variance:")
cumulative = 0
for i, ev in enumerate(pca_full.explained_variance_ratio_):
    cumulative += ev
    print(f"    PC{i+1}: {ev*100:6.2f}%   (cumulative {cumulative*100:.1f}%)")
    if cumulative >= 0.95:
        print(f"    → 95% variance captured with {i+1} PCs")
        break

plot_scree(pca_full)
plot_loading_heatmap(pca_full, feat_cols)
plot_biplot(pca_full, X_pca_full, feat_cols)

# Use first 5 PCs for clustering (capture ~90%+ variance)
pca_5, X_pca_5 = fit_pca(X_scaled, n_components=5)

# ── STEP 5: Optimal K ─────────────────────────────────────────────────────────
print("\n[5/8] Determining optimal K …")
print("  Elbow Method:")
elbow_method(X_pca_5)
print("\n  Silhouette Scores:")
sil_scores = silhouette_analysis(X_pca_5)
best_k = max(sil_scores, key=sil_scores.get)
print(f"\n  Best K by Silhouette: {best_k}")

# ── STEP 6: K-Means (K=4) ────────────────────────────────────────────────────
print("\n[6/8] Fitting K-Means (K=4) …")
km_model, raw_labels = fit_kmeans(X_pca_5, k=4)
labels = remap_clusters(df, raw_labels)
plot_silhouette_diagram(X_pca_5, labels)

df["Cluster"]       = labels
df["Cluster_Label"] = df["Cluster"].map(BUSINESS_LABELS)

# ── STEP 7: Cluster profiles ──────────────────────────────────────────────────
print("\n[7/8] Cluster profiling …")
profile_cols = [
    "Age", "Annual_Income", "Spending_Score",
    "Purchase_Frequency", "Average_Order_Value",
    "Total_Spending", "Website_Visits_Per_Month",
    "Days_Since_Last_Purchase", "Product_Return_Rate",
]
profile = df.groupby("Cluster_Label")[profile_cols].mean().round(2)
print("\n" + "─"*70)
print("  CLUSTER PROFILES")
print("─"*70)
print(profile.T.to_string())

# Count & membership breakdown
counts = df["Cluster_Label"].value_counts().sort_index()
print("\n  Cluster Sizes:")
for label, count in counts.items():
    print(f"    {label}: {count} ({count/len(df)*100:.1f}%)")

# ── STEP 8: Visualize ─────────────────────────────────────────────────────────
print("\n[8/8] Cluster visualizations …")
plot_cluster_scatter(X_pca_5, labels, pca_5)
plot_cluster_profiles(df)
plot_cluster_distributions(df)
plot_cluster_size(df)
plot_membership_by_cluster(df)

# ── Save enriched dataset ──────────────────────────────────────────────────────
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT_PATH, index=False)
print(f"\n✅  Enriched dataset saved → {OUT_PATH.name}")

print("\n" + "="*55)
print("  ANALYSIS COMPLETE")
print(f"  Plots saved to: outputs/plots/")
print("="*55 + "\n")
