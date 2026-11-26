"""
Generate a controlled synthetic banking uplift dataset.

Purpose
-------
This dataset is SYNTHETIC. It is designed to demonstrate heterogeneous
treatment effects for uplift modeling, not to represent real bank customers.

Key design:
- Treatment is randomly assigned 50/50.
- Outcome is a post-treatment binary response/retention indicator.
- Treatment effect varies systematically with customer characteristics.
- True individual treatment effect is stored ONLY for evaluation.
  It must never be used as a model feature.

Run from the project root:
    python src\generate_banking_uplift_synthetic.py
"""

from pathlib import Path
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "data" / "banking_customer_uplift_20000_v2.csv"

N = 20_000
SEED = 2026


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    rng = np.random.default_rng(SEED)

    # -----------------------------
    # 1. Customer characteristics
    # -----------------------------
    customer_id = np.arange(1, N + 1)

    age = np.clip(
        np.round(rng.normal(42, 11, N)),
        18, 75
    ).astype(int)

    tenure = np.clip(
        np.round(rng.gamma(shape=3.0, scale=2.0, size=N)),
        0.5, 20
    )

    credit_score = np.clip(
        np.round(rng.normal(690, 55, N)),
        450, 850
    ).astype(int)

    balance = np.clip(
        rng.lognormal(mean=np.log(75_000), sigma=0.65, size=N),
        1_000, 500_000
    )

    num_products = rng.choice(
        [1, 2, 3, 4],
        size=N,
        p=[0.28, 0.47, 0.20, 0.05]
    )

    monthly_transactions = np.clip(
        np.round(rng.normal(24, 9, N)),
        2, 60
    ).astype(int)

    online_banking = rng.binomial(1, 0.68, N)
    credit_card = rng.binomial(1, 0.56, N)
    loan = rng.binomial(1, 0.32, N)

    # -----------------------------------------
    # 2. Random treatment assignment
    # -----------------------------------------
    treatment = rng.binomial(1, 0.50, N)

    # ---------------------------------------------------------
    # 3. Baseline response probability under control
    # ---------------------------------------------------------
    # This is a synthetic retention/response probability.
    # It depends on customer characteristics.
    engagement = np.clip(monthly_transactions / 40.0, 0, 1)

    baseline_logit = (
        -2.15
        + 0.0035 * (credit_score - 650)
        + 0.055 * tenure
        + 0.22 * (num_products - 1)
        + 0.45 * online_banking
        + 0.22 * credit_card
        + 0.16 * loan
        + 0.45 * engagement
        - 0.0000025 * balance
    )

    p_control = sigmoid(baseline_logit)

    # ---------------------------------------------------------
    # 4. Heterogeneous treatment effect
    # ---------------------------------------------------------
    # Retention treatment is intentionally more useful for:
    # - lower-engagement customers
    # - customers with fewer products
    # - customers with a loan
    # - moderate credit scores
    #
    # It is less useful for already highly engaged customers.
    #
    # This creates learnable treatment-response heterogeneity.
    engagement_need = 1.0 - engagement

    treatment_effect_logit = (
        -0.10
        + 0.95 * engagement_need
        + 0.28 * (num_products <= 2)
        + 0.20 * loan
        - 0.25 * (num_products >= 4)
        - 0.35 * (credit_score >= 760)
    )

    # Convert the treatment effect into a probability-scale ITE.
    p_treatment = sigmoid(
        baseline_logit + treatment_effect_logit
    )

    true_uplift = p_treatment - p_control

    # ---------------------------------------------------------
    # 5. Generate observed post-treatment outcome
    # ---------------------------------------------------------
    outcome_probability = np.where(
        treatment == 1,
        p_treatment,
        p_control
    )

    outcome = rng.binomial(1, outcome_probability, N)

    # ---------------------------------------------------------
    # 6. Build dataset
    # ---------------------------------------------------------
    df = pd.DataFrame({
        "Customer_ID": customer_id,
        "Age": age,
        "Tenure_Years": tenure,
        "Credit_Score": credit_score,
        "Balance": np.round(balance, 2),
        "Num_Products": num_products,
        "Monthly_Transactions": monthly_transactions,
        "Online_Banking": online_banking,
        "Credit_Card": credit_card,
        "Loan": loan,
        "Treatment": treatment,
        "Outcome": outcome,

        # Ground truth for synthetic-data evaluation ONLY.
        # Never use this as a model feature.
        "True_Uplift": true_uplift
    })

    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    treated = df[df["Treatment"] == 1]
    control = df[df["Treatment"] == 0]

    observed_uplift = treated["Outcome"].mean() - control["Outcome"].mean()

    print("=" * 70)
    print("CONTROLLED SYNTHETIC BANKING UPLIFT DATASET")
    print("=" * 70)
    print(f"Rows: {len(df):,}")
    print(f"Treatment: {len(treated):,}")
    print(f"Control: {len(control):,}")
    print(f"Observed treatment outcome: {treated['Outcome'].mean():.4%}")
    print(f"Observed control outcome:   {control['Outcome'].mean():.4%}")
    print(f"Observed uplift:            {observed_uplift:.4%}")
    print(f"Mean true uplift:           {df['True_Uplift'].mean():.4%}")
    print(f"Min true uplift:            {df['True_Uplift'].min():.4%}")
    print(f"Max true uplift:            {df['True_Uplift'].max():.4%}")
    print()
    print("IMPORTANT: True_Uplift is ground truth for evaluation only.")
    print("It must NOT be included in model training.")
    print()
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
