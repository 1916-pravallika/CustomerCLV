import pandas as pd
import numpy as np
import os


# ============================================================
# PHASE 7B
# CORRECTED INTEGRATED RETENTION DECISION ENGINE
# ============================================================

print("=" * 70)
print("PHASE 7B - INTEGRATED RETENTION DECISION ENGINE")
print("=" * 70)


# ------------------------------------------------------------
# 1. FILE PATHS
# ------------------------------------------------------------

risk_file = "results/customer_retention_risk_scores.csv"
value_file = "results/customer_value_scores.csv"

output_file = "results/integrated_retention_priorities.csv"
summary_file = "results/integrated_strategy_comparison.csv"


# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------

print("\nLoading risk scores...")

risk_df = pd.read_csv(risk_file)

print("Risk data shape:", risk_df.shape)
print("Risk columns:")
print(risk_df.columns.tolist())


print("\nLoading customer value scores...")

value_df = pd.read_csv(value_file)

print("Value data shape:", value_df.shape)
print("Value columns:")
print(value_df.columns.tolist())


# ------------------------------------------------------------
# 3. SELECT REQUIRED COLUMNS
# ------------------------------------------------------------

risk_columns = [
    "Customer_ID",
    "Retention_Risk",
    "Logistic_Risk_Probability",
    "Random_Forest_Risk_Probability",
    "Gradient_Boosting_Risk_Probability"
]

value_columns = [
    "Customer_ID",
    "Customer_Value_Score",
    "Value_Segment"
]

risk_df = risk_df[risk_columns]
value_df = value_df[value_columns]


# ------------------------------------------------------------
# 4. MERGE
# ------------------------------------------------------------

df = risk_df.merge(
    value_df,
    on="Customer_ID",
    how="inner"
)

print("\nMerged data shape:", df.shape)


# ------------------------------------------------------------
# 5. CHECK DUPLICATES
# ------------------------------------------------------------

duplicate_count = df["Customer_ID"].duplicated().sum()

print("Duplicate customers after merge:", duplicate_count)


# ------------------------------------------------------------
# 6. RISK SCORE
# ------------------------------------------------------------
#
# IMPORTANT:
# Do NOT use binary Retention_Risk as the prioritization score.
#
# Use the Random Forest predicted probability instead.
#
# This gives a continuous estimate between 0 and 1.
# ------------------------------------------------------------

df["Risk_Score"] = df["Random_Forest_Risk_Probability"]


# ------------------------------------------------------------
# 7. NORMALIZE RISK
# ------------------------------------------------------------

risk_min = df["Risk_Score"].min()
risk_max = df["Risk_Score"].max()

df["Risk_Normalized"] = (
    (df["Risk_Score"] - risk_min)
    / (risk_max - risk_min)
)


# ------------------------------------------------------------
# 8. NORMALIZE CUSTOMER VALUE
# ------------------------------------------------------------
#
# Customer_Value_Score is already on a 0-100 scale.
#
# Convert to 0-1 for combining with risk.
# ------------------------------------------------------------

df["Value_Normalized"] = (
    df["Customer_Value_Score"] / 100
)


# ------------------------------------------------------------
# 9. STRATEGY 1 - RISK ONLY
# ------------------------------------------------------------

df["Risk_Only_Score"] = (
    df["Risk_Normalized"]
)


# ------------------------------------------------------------
# 10. STRATEGY 2 - VALUE ONLY
# ------------------------------------------------------------

df["Value_Only_Score"] = (
    df["Value_Normalized"]
)


# ------------------------------------------------------------
# 11. STRATEGY 3 - RISK + VALUE
# ------------------------------------------------------------
#
# Equal weighting:
#
# 50% Risk
# 50% Value
# ------------------------------------------------------------

df["Risk_Value_Score"] = (
    0.50 * df["Risk_Normalized"]
    + 0.50 * df["Value_Normalized"]
)


# ------------------------------------------------------------
# 12. TREATMENT RESPONSE SCENARIOS
# ------------------------------------------------------------
#
# We DO NOT assign Criteo uplift scores to banking customers.
#
# Instead, we evaluate hypothetical treatment-response
# scenarios.
#
# These are NOT predicted banking uplift values.
# ------------------------------------------------------------

scenario_values = {
    "No_Response": 0.00,
    "Low_Response": 0.05,
    "Moderate_Response": 0.10,
    "High_Response": 0.20
}


# ------------------------------------------------------------
# 13. CREATE SCENARIO SCORES
# ------------------------------------------------------------
#
# Integrated score:
#
# 40% Risk
# 40% Value
# 20% Treatment Response
#
# Treatment response is a population-level scenario.
#
# Since the scenario value is constant for all customers,
# it does not artificially create customer-level uplift.
# ------------------------------------------------------------

for scenario_name, treatment_response in scenario_values.items():

    column_name = f"Integrated_{scenario_name}"

    df[column_name] = (
        0.40 * df["Risk_Normalized"]
        + 0.40 * df["Value_Normalized"]
        + 0.20 * treatment_response
    )


# ------------------------------------------------------------
# 14. PRIORITY BASED ON RISK + VALUE
# ------------------------------------------------------------
#
# This is the actual customer-level ranking we can defend
# using the banking dataset.
# ------------------------------------------------------------

df["Priority_Score"] = df["Risk_Value_Score"]


# ------------------------------------------------------------
# 15. PRIORITY SEGMENTS
# ------------------------------------------------------------
#
# Top 20%       = High Priority
# Next 30%      = Medium Priority
# Remaining 50% = Lower Priority
# ------------------------------------------------------------

df["Priority_Percentile"] = (
    df["Priority_Score"].rank(pct=True)
)


df["Priority_Segment"] = np.select(
    [
        df["Priority_Percentile"] >= 0.80,
        df["Priority_Percentile"] >= 0.50
    ],
    [
        "High Priority",
        "Medium Priority"
    ],
    default="Lower Priority"
)


# ------------------------------------------------------------
# 16. RISK SEGMENTS
# ------------------------------------------------------------

df["Risk_Segment"] = pd.qcut(
    df["Risk_Score"],
    q=3,
    labels=["Low Risk", "Medium Risk", "High Risk"],
    duplicates="drop"
)


# ------------------------------------------------------------
# 17. VALUE SEGMENTS
# ------------------------------------------------------------

# Keep the existing value segment from the value model.
# ------------------------------------------------------------


# ------------------------------------------------------------
# 18. RISK-VALUE QUADRANTS
# ------------------------------------------------------------

risk_median = df["Risk_Normalized"].median()
value_median = df["Value_Normalized"].median()


df["Risk_Value_Quadrant"] = np.select(
    [
        (df["Risk_Normalized"] >= risk_median) &
        (df["Value_Normalized"] >= value_median),

        (df["Risk_Normalized"] >= risk_median) &
        (df["Value_Normalized"] < value_median),

        (df["Risk_Normalized"] < risk_median) &
        (df["Value_Normalized"] >= value_median)
    ],
    [
        "High Risk - High Value",
        "High Risk - Lower Value",
        "Lower Risk - High Value"
    ],
    default="Lower Risk - Lower Value"
)


# ------------------------------------------------------------
# 19. SORT
# ------------------------------------------------------------

df = df.sort_values(
    "Priority_Score",
    ascending=False
)


# ------------------------------------------------------------
# 20. SAVE CUSTOMER-LEVEL RESULTS
# ------------------------------------------------------------

os.makedirs("results", exist_ok=True)

df.to_csv(
    output_file,
    index=False
)

print("\nCustomer-level output saved:")
print(output_file)


# ------------------------------------------------------------
# 21. STRATEGY COMPARISON
# ------------------------------------------------------------

strategies = {
    "Risk Only": "Risk_Only_Score",
    "Value Only": "Value_Only_Score",
    "Risk + Value": "Risk_Value_Score",
    "Integrated - No Response": "Integrated_No_Response",
    "Integrated - Low Response": "Integrated_Low_Response",
    "Integrated - Moderate Response": "Integrated_Moderate_Response",
    "Integrated - High Response": "Integrated_High_Response"
}


comparison_rows = []


for strategy_name, score_column in strategies.items():

    temp = df.sort_values(
        score_column,
        ascending=False
    ).copy()

    n = len(temp)

    # Top 10%
    top_10_n = max(1, int(n * 0.10))

    top_10 = temp.head(top_10_n)

    # Top 20%
    top_20_n = max(1, int(n * 0.20))

    top_20 = temp.head(top_20_n)

    row = {
        "Strategy": strategy_name,

        "Top_10_Count": len(top_10),

        "Top_10_Average_Risk":
            top_10["Risk_Score"].mean(),

        "Top_10_Average_Value":
            top_10["Customer_Value_Score"].mean(),

        "Top_10_High_Value_Percentage":
            (top_10["Value_Segment"] == "High").mean() * 100,

        "Top_20_Count": len(top_20),

        "Top_20_Average_Risk":
            top_20["Risk_Score"].mean(),

        "Top_20_Average_Value":
            top_20["Customer_Value_Score"].mean(),

        "Top_20_High_Value_Percentage":
            (top_20["Value_Segment"] == "High").mean() * 100
    }

    comparison_rows.append(row)


comparison_df = pd.DataFrame(comparison_rows)


# ------------------------------------------------------------
# 22. SAVE STRATEGY COMPARISON
# ------------------------------------------------------------

comparison_df.to_csv(
    summary_file,
    index=False
)

print("\nStrategy comparison saved:")
print(summary_file)


# ------------------------------------------------------------
# 23. DISPLAY RESULTS
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("STRATEGY COMPARISON")
print("=" * 70)

print(
    comparison_df.to_string(index=False)
)


# ------------------------------------------------------------
# 24. DISPLAY PRIORITY DISTRIBUTION
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("PRIORITY DISTRIBUTION")
print("=" * 70)

print(
    df["Priority_Segment"].value_counts()
)


# ------------------------------------------------------------
# 25. DISPLAY RISK-VALUE QUADRANTS
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("RISK-VALUE QUADRANTS")
print("=" * 70)

print(
    df["Risk_Value_Quadrant"].value_counts()
)


# ------------------------------------------------------------
# 26. DISPLAY TOP CUSTOMERS
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("TOP 20 PRIORITY CUSTOMERS")
print("=" * 70)

display_columns = [
    "Customer_ID",
    "Risk_Score",
    "Customer_Value_Score",
    "Value_Segment",
    "Priority_Score",
    "Priority_Segment",
    "Risk_Value_Quadrant"
]

print(
    df[display_columns]
    .head(20)
    .to_string(index=False)
)


print("\n" + "=" * 70)
print("PHASE 7B COMPLETED")
print("=" * 70)