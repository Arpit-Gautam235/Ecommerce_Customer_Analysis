# E-Commerce Customer Analysis using PCA and K-Means Clustering

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange?logo=scikit-learn)
![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-150458?logo=pandas)
![License](https://img.shields.io/badge/License-MIT-green)

> **Unsupervised machine learning pipeline** that segments 1,200 e-commerce customers
> into four actionable business groups using Principal Component Analysis (PCA) for
> dimensionality reduction and K-Means clustering for segmentation.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Running the Analysis](#running-the-analysis)
- [Results](#results)
- [Business Recommendations](#business-recommendations)
- [Skills Demonstrated](#skills-demonstrated)

---

## Project Overview

This project applies a full end-to-end unsupervised ML workflow to e-commerce customer
data. The goal is to automatically discover natural groupings of customers so the
marketing and product teams can tailor strategies to each segment.

**Pipeline steps:**
1. Synthetic dataset generation (1,200 customers, 12 features)
2. Exploratory Data Analysis (EDA)
3. Data cleaning: missing values, duplicates, outlier winsorisation
4. Feature encoding and StandardScaler normalisation
5. PCA — dimensionality reduction and variance analysis
6. Optimal K selection — Elbow Method + Silhouette Score
7. K-Means clustering (K = 4)
8. Cluster profiling and business labelling

---

## Dataset

| Feature | Type | Description |
|---------|------|-------------|
| Customer_ID | String | Unique identifier |
| Age | Integer | Customer age (18–70) |
| Gender | Categorical | Male / Female / Other |
| Annual_Income | Float | Annual income ($K) |
| Spending_Score | Float | Platform spending score (0–100) |
| Purchase_Frequency | Integer | Orders per year |
| Average_Order_Value | Float | Avg. basket size ($) |
| Total_Spending | Float | Total lifetime spend ($) |
| Website_Visits_Per_Month | Integer | Monthly site visits |
| Days_Since_Last_Purchase | Integer | Recency indicator |
| Product_Return_Rate | Float | Proportion of items returned |
| Membership_Status | Categorical | Basic / Silver / Gold / Premium |

---

## Project Structure

```
Ecommerce_Customer_Analysis/
│
├── data/
│   └── ecommerce_customers.csv          # Raw synthetic dataset
│
├── src/
│   ├── generate_dataset.py              # Synthetic data generation
│   ├── preprocessing.py                 # Cleaning, encoding, scaling
│   ├── pca_analysis.py                  # PCA fitting + plots
│   ├── clustering.py                    # Elbow, Silhouette, K-Means
│   └── visualization.py                 # All EDA & cluster visualizations
│
├── outputs/
│   ├── plots/                           # 14 professional PNG charts
│   └── ecommerce_customers_clustered.csv
│
├── reports/
│   └── project_report.pdf               # Full PDF report
│
├── run_analysis.py                      # ← Run this to reproduce everything
├── requirements.txt
└── README.md
```

---

## Setup & Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/Ecommerce_Customer_Analysis.git
cd Ecommerce_Customer_Analysis

# Create a virtual environment
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## Running the Analysis

```bash
# Run the complete pipeline (generates data, all plots, enriched CSV)
python run_analysis.py
```

All plots are saved to `outputs/plots/`. The enriched dataset with cluster labels
is saved to `outputs/ecommerce_customers_clustered.csv`.

---

## Results

### PCA Explained Variance

| Components | Cumulative Variance |
|-----------|-------------------|
| 1 | 57.0% |
| 2 | 66.8% |
| 4 | 80.3% |
| 5 | 86.1% |
| 8 | 96.0% |

**5 principal components** were selected for clustering (capturing 86% variance).

### Customer Segments

| Cluster | Label | Size | Avg. Total Spend |
|---------|-------|------|-----------------|
| 0 | Budget Shoppers | 45.0% | $189 |
| 1 | Occasional Buyers | 32.8% | $1,347 |
| 2 | Regular Mid-Spenders | 2.8% | $1,568 |
| 3 | Premium Loyalists | 19.5% | $6,396 |

### Silhouette Score: **0.364**

---

## Business Recommendations

### Budget Shoppers (45%)
- Offer flash sales, vouchers, and first-order discounts
- Focus on low-price-point product recommendations
- Run loyalty nudge campaigns to upgrade to Silver membership

### Occasional Buyers (33%)
- Re-engagement email sequences after 30 days of inactivity
- Personalised "You might also like" recommendations
- Seasonal promotions tied to their past purchase categories

### Regular Mid-Spenders (3%)
- Fast-track to Gold membership with spend milestones
- Bundle offers and cross-sell complementary categories
- VIP early access to new product launches

### Premium Loyalists (20%)
- Premium concierge service and dedicated account manager
- Exclusive loyalty rewards and cashback programmes
- Co-creation opportunities (beta products, reviews, community)

---

## Skills Demonstrated

- **Python** — NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn
- **Data Engineering** — synthetic data generation, ETL pipeline
- **Exploratory Data Analysis** — distributions, correlations, outlier detection
- **Feature Engineering** — one-hot encoding, ordinal encoding, StandardScaler
- **Dimensionality Reduction** — PCA, scree plots, loading heatmaps, biplots
- **Unsupervised ML** — K-Means, Elbow Method, Silhouette Score
- **Business Insight** — cluster profiling, segment labelling, actionable recommendations
- **Data Visualisation** — 14 professional charts across EDA and ML outputs

---

## License

MIT © 2025 — Arpit
