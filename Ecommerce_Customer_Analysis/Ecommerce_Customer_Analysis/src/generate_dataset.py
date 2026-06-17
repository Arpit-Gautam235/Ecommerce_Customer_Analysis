"""
generate_dataset.py
-------------------
Generates a realistic synthetic e-commerce customer dataset with 1200 records.
Customers are drawn from four latent behavioural archetypes so that
PCA + K-Means can recover meaningful, interpretable segments.
"""

import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
N_CUSTOMERS = 1200
OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "ecommerce_customers.csv"


def generate_dataset(n: int = N_CUSTOMERS, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # ── Archetype weights ────────────────────────────────────────────────────
    # 0: Budget Shoppers      ~30 %
    # 1: Occasional Buyers    ~25 %
    # 2: Regular Mid-Spenders ~25 %
    # 3: Premium Loyalists    ~20 %
    archetypes = rng.choice([0, 1, 2, 3], size=n,
                            p=[0.30, 0.25, 0.25, 0.20])

    records = []
    for i, arch in enumerate(archetypes):
        cid = f"CUST{i+1001:05d}"

        # ── Age ──────────────────────────────────────────────────────────────
        age_mu = [32, 45, 38, 50][arch]
        age = int(np.clip(rng.normal(age_mu, 8), 18, 70))

        # ── Gender ───────────────────────────────────────────────────────────
        gender = rng.choice(["Male", "Female", "Other"],
                            p=[0.47, 0.50, 0.03])

        # ── Annual Income (₹ thousands, USD-equivalent scale) ────────────────
        income_mu = [28, 55, 75, 130][arch]
        annual_income = round(float(np.clip(rng.normal(income_mu, 10), 15, 200)), 2)

        # ── Spending Score (0-100) ───────────────────────────────────────────
        ss_mu = [25, 40, 60, 82][arch]
        spending_score = round(float(np.clip(rng.normal(ss_mu, 10), 1, 100)), 1)

        # ── Purchase Frequency (orders/year) ────────────────────────────────
        pf_mu = [4, 8, 18, 36][arch]
        purchase_frequency = max(1, int(rng.normal(pf_mu, pf_mu * 0.25)))

        # ── Average Order Value ($) ──────────────────────────────────────────
        aov_mu = [22, 55, 95, 180][arch]
        avg_order_value = round(float(np.clip(rng.normal(aov_mu, aov_mu * 0.20), 10, 500)), 2)

        # ── Total Spending ($) ───────────────────────────────────────────────
        total_spending = round(purchase_frequency * avg_order_value
                               * rng.uniform(0.90, 1.10), 2)

        # ── Website Visits / Month ───────────────────────────────────────────
        wv_mu = [3, 6, 12, 22][arch]
        website_visits = max(1, int(rng.normal(wv_mu, wv_mu * 0.30)))

        # ── Days Since Last Purchase ─────────────────────────────────────────
        dslp_mu = [120, 75, 30, 10][arch]
        days_since_last = max(0, int(rng.exponential(dslp_mu)))

        # ── Product Return Rate (0.0 – 0.5) ─────────────────────────────────
        prr_mu = [0.18, 0.12, 0.08, 0.04][arch]
        return_rate = round(float(np.clip(rng.normal(prr_mu, 0.04), 0.0, 0.50)), 3)

        # ── Membership Status ────────────────────────────────────────────────
        membership = rng.choice(
            ["Basic", "Silver", "Gold", "Premium"],
            p=[[0.70, 0.22, 0.07, 0.01],
               [0.40, 0.40, 0.17, 0.03],
               [0.10, 0.35, 0.40, 0.15],
               [0.02, 0.08, 0.30, 0.60]][arch]
        )

        records.append({
            "Customer_ID":            cid,
            "Age":                    age,
            "Gender":                 gender,
            "Annual_Income":          annual_income,
            "Spending_Score":         spending_score,
            "Purchase_Frequency":     purchase_frequency,
            "Average_Order_Value":    avg_order_value,
            "Total_Spending":         total_spending,
            "Website_Visits_Per_Month": website_visits,
            "Days_Since_Last_Purchase": days_since_last,
            "Product_Return_Rate":    return_rate,
            "Membership_Status":      membership,
        })

    df = pd.DataFrame(records)

    # ── Inject ~3 % realistic missingness ────────────────────────────────────
    for col in ["Annual_Income", "Spending_Score", "Product_Return_Rate"]:
        mask = rng.random(n) < 0.03
        df.loc[mask, col] = np.nan

    # ── Inject ~1 % duplicate rows ───────────────────────────────────────────
    dup_idx = rng.choice(df.index, size=12, replace=False)
    df = pd.concat([df, df.loc[dup_idx]], ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    return df


if __name__ == "__main__":
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = generate_dataset()
    df.to_csv(OUT_PATH, index=False)
    print(f"✅  Dataset saved  →  {OUT_PATH}")
    print(f"   Shape : {df.shape}")
    print(f"   Nulls :\n{df.isnull().sum()[df.isnull().sum() > 0]}")
