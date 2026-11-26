# ============================================================
# PHASE 7 - INTEGRATED PRIORITY ENGINE
# Customer Retention Analytics
# ============================================================

import os
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

RISK_PATH = "results/hgb_customer_risk_scores.csv"
VALUE_PATH = "results/hgb_customer_future_value.csv"
SEGMENT_PATH = "results/customer_segments.csv"

PRIORITY_OUTPUT = (
    "results/integrated_priority_scores.csv"
)

SUMMARY_OUTPUT = (
    "results/integrated_priority_summary.csv"
)

MATRIX_OUTPUT = (
    "results/priority_matrix.csv"
)

STRATEGY_OUTPUT = (
    "results/strategy_comparison.csv"
)

RANDOM_STATE = 42


# ============================================================
# CREATE RESULTS DIRECTORY
# ============================================================

os.makedirs("results", exist_ok=True)


print("=" * 70)
print("PHASE 7 - INTEGRATED PRIORITY ENGINE")
print("=" * 70)


# ============================================================
# 1. LOAD HGB RISK SCORES
# ============================================================

print("\nLoading HGB retention-risk scores...")

risk_df = pd.read_csv(
    RISK_PATH
)

print(
    "Risk dataset shape:",
    risk_df.shape
)

required_risk_columns = [
    "Customer_ID",
    "HGB_Risk_Probability"
]

for column in required_risk_columns:

    if column not in risk_df.columns:

        raise ValueError(
            f"{column} not found in HGB risk file."
        )


# ============================================================
# 2. LOAD HGB FUTURE VALUE
# ============================================================

print("\nLoading HGB future-value predictions...")

value_df = pd.read_csv(
    VALUE_PATH
)

print(
    "Value dataset shape:",
    value_df.shape
)

required_value_columns = [
    "Customer_ID",
    "Predicted_Future_Value"
]

for column in required_value_columns:

    if column not in value_df.columns:

        raise ValueError(
            f"{column} not found in future-value file."
        )


# ============================================================
# 3. LOAD K-PROTOTYPES SEGMENTS
# ============================================================

print("\nLoading K-Prototypes customer segments...")

segment_df = pd.read_csv(
    SEGMENT_PATH
)

print(
    "Segment dataset shape:",
    segment_df.shape
)

required_segment_columns = [
    "Customer_ID",
    "Cluster",
    "Customer_Segment"
]

for column in required_segment_columns:

    if column not in segment_df.columns:

        raise ValueError(
            f"{column} not found in segment file."
        )


# ============================================================
# 4. CHECK DUPLICATES
# ============================================================

print("\nChecking customer uniqueness...")

print(
    "Risk duplicate customers:",
    risk_df["Customer_ID"].duplicated().sum()
)

print(
    "Value duplicate customers:",
    value_df["Customer_ID"].duplicated().sum()
)

print(
    "Segment duplicate customers:",
    segment_df["Customer_ID"].duplicated().sum()
)


# ============================================================
# 5. MERGE RISK + VALUE + SEGMENT
# ============================================================

print("\nMerging customer-level information...")


df = risk_df[
    [
        "Customer_ID",
        "HGB_Risk_Probability"
    ]
].merge(
    value_df[
        [
            "Customer_ID",
            "Predicted_Future_Value"
        ]
    ],
    on="Customer_ID",
    how="inner"
)


df = df.merge(
    segment_df[
        [
            "Customer_ID",
            "Cluster",
            "Customer_Segment"
        ]
    ],
    on="Customer_ID",
    how="left"
)


print(
    "Integrated dataset shape:",
    df.shape
)


# ============================================================
# 6. VALIDATE CUSTOMER COUNT
# ============================================================

if df["Customer_ID"].duplicated().any():

    raise ValueError(
        "Duplicate Customer_ID values detected "
        "after merging datasets."
    )


print(
    "\nUnique customers:",
    df["Customer_ID"].nunique()
)


# ============================================================
# 7. CHECK MISSING VALUES
# ============================================================

print("\nChecking missing values...")

print(
    df.isnull().sum()
)


if df.isnull().sum().sum() > 0:

    raise ValueError(
        "Missing values detected in integrated dataset."
    )


# ============================================================
# 8. NORMALIZE RETENTION RISK
# ============================================================

# Min-Max normalization:
#
# Risk_Normalized =
# (Risk - Minimum Risk) /
# (Maximum Risk - Minimum Risk)

risk_min = (
    df["HGB_Risk_Probability"]
    .min()
)

risk_max = (
    df["HGB_Risk_Probability"]
    .max()
)


if risk_max == risk_min:

    df["Risk_Normalized"] = 0.5

else:

    df["Risk_Normalized"] = (
        df["HGB_Risk_Probability"]
        - risk_min
    ) / (
        risk_max
        - risk_min
    )


# ============================================================
# 9. NORMALIZE FUTURE VALUE
# ============================================================

value_min = (
    df["Predicted_Future_Value"]
    .min()
)

value_max = (
    df["Predicted_Future_Value"]
    .max()
)


if value_max == value_min:

    df["Value_Normalized"] = 0.5

else:

    df["Value_Normalized"] = (
        df["Predicted_Future_Value"]
        - value_min
    ) / (
        value_max
        - value_min
    )


# ============================================================
# 10. CREATE HIGH / LOW RISK AND VALUE
# ============================================================

# Median-based thresholds are used so that the categories
# represent the relative position of customers in this dataset.

risk_threshold = (
    df["HGB_Risk_Probability"]
    .median()
)

value_threshold = (
    df["Predicted_Future_Value"]
    .median()
)


df["Risk_Level"] = np.where(
    df["HGB_Risk_Probability"]
    >= risk_threshold,
    "High Risk",
    "Lower Risk"
)


df["Value_Level"] = np.where(
    df["Predicted_Future_Value"]
    >= value_threshold,
    "High Value",
    "Lower Value"
)


# ============================================================
# 11. CREATE RISK-VALUE PRIORITY MATRIX
# ============================================================

def assign_priority_matrix(row):

    high_risk = (
        row["Risk_Level"]
        == "High Risk"
    )

    high_value = (
        row["Value_Level"]
        == "High Value"
    )


    if high_risk and high_value:

        return "High Risk - High Value"

    elif high_risk and not high_value:

        return "High Risk - Lower Value"

    elif not high_risk and high_value:

        return "Lower Risk - High Value"

    else:

        return "Lower Risk - Lower Value"


df["Priority_Matrix"] = (
    df.apply(
        assign_priority_matrix,
        axis=1
    )
)


# ============================================================
# 12. CREATE INTEGRATED PRIORITY SCORE
# ============================================================

# Risk is important because customers with high retention
# risk need attention.
#
# Value is important because high-value customers have
# greater potential business importance.
#
# Equal weighting is used for transparency:
#
# Priority Score =
# 0.50 * Risk +
# 0.50 * Value

df["Integrated_Priority_Score"] = (
    0.50 * df["Risk_Normalized"]
    +
    0.50 * df["Value_Normalized"]
)


# ============================================================
# 13. PRIORITY LEVEL
# ============================================================

priority_33 = (
    df["Integrated_Priority_Score"]
    .quantile(0.67)
)

priority_66 = (
    df["Integrated_Priority_Score"]
    .quantile(0.90)
)


def assign_priority_level(score):

    if score >= priority_66:

        return "High"

    elif score >= priority_33:

        return "Medium"

    else:

        return "Lower"


df["Priority_Level"] = (
    df["Integrated_Priority_Score"]
    .apply(assign_priority_level)
)


# ============================================================
# 14. RANK CUSTOMERS
# ============================================================

df["Priority_Rank"] = (
    df["Integrated_Priority_Score"]
    .rank(
        ascending=False,
        method="first"
    )
    .astype(int)
)


df = (
    df.sort_values(
        "Integrated_Priority_Score",
        ascending=False
    )
    .reset_index(drop=True)
)


# ============================================================
# 15. DISPLAY PRIORITY RESULTS
# ============================================================

print("\n" + "=" * 70)
print("INTEGRATED PRIORITY RESULTS")
print("=" * 70)


print("\nRisk threshold:")
print(
    f"{risk_threshold:.6f}"
)


print("\nFuture-value threshold:")
print(
    f"{value_threshold:,.2f}"
)


print("\nPriority distribution:")

print(
    df["Priority_Level"]
    .value_counts()
)


print("\nPriority matrix distribution:")

print(
    df["Priority_Matrix"]
    .value_counts()
)


# ============================================================
# 16. SAVE CUSTOMER-LEVEL PRIORITY
# ============================================================

priority_columns = [
    "Customer_ID",

    "Cluster",
    "Customer_Segment",

    "HGB_Risk_Probability",
    "Risk_Normalized",
    "Risk_Level",

    "Predicted_Future_Value",
    "Value_Normalized",
    "Value_Level",

    "Priority_Matrix",

    "Integrated_Priority_Score",
    "Priority_Level",
    "Priority_Rank"
]


df[
    priority_columns
].to_csv(
    PRIORITY_OUTPUT,
    index=False
)


print(
    "\nSaved:",
    PRIORITY_OUTPUT
)


# ============================================================
# 17. PRIORITY MATRIX SUMMARY
# ============================================================

matrix_summary = (
    df.groupby(
        "Priority_Matrix"
    )
    .agg(
        Customer_Count=(
            "Customer_ID",
            "count"
        ),

        Average_Risk=(
            "HGB_Risk_Probability",
            "mean"
        ),

        Average_Future_Value=(
            "Predicted_Future_Value",
            "mean"
        ),

        Average_Priority_Score=(
            "Integrated_Priority_Score",
            "mean"
        )
    )
    .reset_index()
)


matrix_summary[
    "Customer_Percentage"
] = (
    matrix_summary["Customer_Count"]
    / len(df)
    * 100
)


matrix_summary = (
    matrix_summary
    .sort_values(
        "Average_Priority_Score",
        ascending=False
    )
    .reset_index(drop=True)
)


print("\n" + "=" * 70)
print("PRIORITY MATRIX SUMMARY")
print("=" * 70)


print(
    matrix_summary.to_string(
        index=False
    )
)


matrix_summary.to_csv(
    MATRIX_OUTPUT,
    index=False
)


print(
    "\nSaved:",
    MATRIX_OUTPUT
)


# ============================================================
# 18. INTEGRATED SUMMARY
# ============================================================

summary_rows = []


for priority in [
    "High",
    "Medium",
    "Lower"
]:

    subset = df[
        df["Priority_Level"]
        == priority
    ]


    if len(subset) == 0:
        continue


    summary_rows.append(
        {
            "Priority_Level":
                priority,

            "Customer_Count":
                len(subset),

            "Customer_Percentage":
                len(subset)
                / len(df)
                * 100,

            "Average_Risk":
                subset[
                    "HGB_Risk_Probability"
                ].mean(),

            "Average_Future_Value":
                subset[
                    "Predicted_Future_Value"
                ].mean(),

            "Average_Priority_Score":
                subset[
                    "Integrated_Priority_Score"
                ].mean()
        }
    )


summary_df = pd.DataFrame(
    summary_rows
)


summary_df.to_csv(
    SUMMARY_OUTPUT,
    index=False
)


print(
    "\nSaved:",
    SUMMARY_OUTPUT
)


# ============================================================
# 19. RISK-ONLY STRATEGY
# ============================================================

df["Risk_Only_Score"] = (
    df["Risk_Normalized"]
)


df["Risk_Only_Rank"] = (
    df["Risk_Only_Score"]
    .rank(
        ascending=False,
        method="first"
    )
)


# ============================================================
# 20. VALUE-ONLY STRATEGY
# ============================================================

df["Value_Only_Score"] = (
    df["Value_Normalized"]
)


df["Value_Only_Rank"] = (
    df["Value_Only_Score"]
    .rank(
        ascending=False,
        method="first"
    )
)


# ============================================================
# 21. STRATEGY COMPARISON
# ============================================================

print("\n" + "=" * 70)
print("STRATEGY COMPARISON")
print("=" * 70)


strategy_results = []


strategies = {
    "Risk Only":
        "Risk_Only_Score",

    "Value Only":
        "Value_Only_Score",

    "Risk + Value":
        "Integrated_Priority_Score"
}


for strategy_name, score_column in strategies.items():

    strategy_sorted = (
        df.sort_values(
            score_column,
            ascending=False
        )
        .reset_index(drop=True)
    )


    for percentage in [
        0.10,
        0.20
    ]:

        number_selected = max(
            1,
            int(
                len(strategy_sorted)
                * percentage
            )
        )


        selected = (
            strategy_sorted
            .head(number_selected)
        )


        high_value_percentage = (
            (
                selected["Value_Level"]
                == "High Value"
            ).mean()
            * 100
        )


        high_risk_percentage = (
            (
                selected["Risk_Level"]
                == "High Risk"
            ).mean()
            * 100
        )


        avg_risk = (
            selected[
                "HGB_Risk_Probability"
            ].mean()
        )


        avg_value = (
            selected[
                "Predicted_Future_Value"
            ].mean()
        )


        avg_score = (
            selected[
                score_column
            ].mean()
        )


        strategy_results.append(
            {
                "Strategy":
                    strategy_name,

                "Top_Percentage":
                    percentage * 100,

                "Customers_Selected":
                    number_selected,

                "Average_Risk":
                    avg_risk,

                "Average_Future_Value":
                    avg_value,

                "High_Risk_Percentage":
                    high_risk_percentage,

                "High_Value_Percentage":
                    high_value_percentage,

                "Average_Strategy_Score":
                    avg_score
            }
        )


strategy_df = pd.DataFrame(
    strategy_results
)


print(
    strategy_df.to_string(
        index=False
    )
)


strategy_df.to_csv(
    STRATEGY_OUTPUT,
    index=False
)


print(
    "\nSaved:",
    STRATEGY_OUTPUT
)


# ============================================================
# 22. TOP PRIORITY CUSTOMERS
# ============================================================

print("\n" + "=" * 70)
print("TOP 10 PRIORITY CUSTOMERS")
print("=" * 70)


top_customers = df[
    [
        "Customer_ID",
        "Cluster",
        "Customer_Segment",
        "HGB_Risk_Probability",
        "Predicted_Future_Value",
        "Priority_Matrix",
        "Integrated_Priority_Score",
        "Priority_Level"
    ]
].head(10)


print(
    top_customers.to_string(
        index=False
    )
)


# ============================================================
# 23. HIGH-RISK HIGH-VALUE CUSTOMERS
# ============================================================

high_risk_high_value = df[
    (
        df["Risk_Level"]
        == "High Risk"
    )
    &
    (
        df["Value_Level"]
        == "High Value"
    )
]


print("\n" + "=" * 70)
print("HIGH-RISK + HIGH-VALUE CUSTOMERS")
print("=" * 70)


print(
    "Number of customers:",
    len(high_risk_high_value)
)


print(
    "Percentage:",
    f"{len(high_risk_high_value) / len(df) * 100:.2f}%"
)


# ============================================================
# 24. SEGMENT-LEVEL ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("CUSTOMER SEGMENT PRIORITY ANALYSIS")
print("=" * 70)


segment_summary = (
    df.groupby(
        [
            "Cluster",
            "Customer_Segment"
        ]
    )
    .agg(
        Customer_Count=(
            "Customer_ID",
            "count"
        ),

        Average_Risk=(
            "HGB_Risk_Probability",
            "mean"
        ),

        Average_Future_Value=(
            "Predicted_Future_Value",
            "mean"
        ),

        Average_Priority=(
            "Integrated_Priority_Score",
            "mean"
        )
    )
    .reset_index()
)


segment_summary[
    "Customer_Percentage"
] = (
    segment_summary[
        "Customer_Count"
    ]
    / len(df)
    * 100
)


print(
    segment_summary.to_string(
        index=False
    )
)


# ============================================================
# 25. UPLIFT STATUS
# ============================================================

print("\n" + "=" * 70)
print("UPLIFT INTEGRATION STATUS")
print("=" * 70)


print(
    "\nIndividual banking-customer uplift:"
)

print(
    "NOT AVAILABLE"
)


print(
    "\nReason:"
)

print(
    "The banking dataset does not contain "
    "randomized treatment/control outcomes."
)


print(
    "\nTherefore:"
)

print(
    "Criteo uplift scores are NOT assigned "
    "to banking customers."
)


print(
    "\nCriteo is used as an external demonstration "
    "of the treatment-response component."
)


# ============================================================
# 26. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("PHASE 7 - INTEGRATED PRIORITY ENGINE COMPLETED")
print("=" * 70)


print(
    "\nTotal customers:",
    len(df)
)


print(
    "\nHigh Priority customers:",
    (
        df["Priority_Level"]
        == "High"
    ).sum()
)


print(
    "Medium Priority customers:",
    (
        df["Priority_Level"]
        == "Medium"
    ).sum()
)


print(
    "Lower Priority customers:",
    (
        df["Priority_Level"]
        == "Lower"
    ).sum()
)


print(
    "\nHigh Risk + High Value:",
    len(high_risk_high_value)
)


print(
    f"High Risk + High Value percentage: "
    f"{len(high_risk_high_value) / len(df) * 100:.2f}%"
)


print("\nFiles created:")

print(
    f"1. {PRIORITY_OUTPUT}"
)

print(
    f"2. {SUMMARY_OUTPUT}"
)

print(
    f"3. {MATRIX_OUTPUT}"
)

print(
    f"4. {STRATEGY_OUTPUT}"
)


print("\n" + "=" * 70)
print("PHASE 7 IS COMPLETE")
print("=" * 70)