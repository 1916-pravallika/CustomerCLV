import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


# ============================================================
# PHASE 8
# INTEGRATED ANALYSIS AND VISUALIZATION
# ============================================================

print("=" * 70)
print("PHASE 8 - INTEGRATED ANALYSIS AND VISUALIZATION")
print("=" * 70)


# ------------------------------------------------------------
# 1. FILE PATHS
# ------------------------------------------------------------

integrated_file = "results/integrated_retention_priorities.csv"
strategy_file = "results/integrated_strategy_comparison.csv"
uplift_file = "results/criteo_uplift_evaluation.csv"
uplift_summary_file = "results/criteo_uplift_evaluation_summary.csv"


# Create figure directory

figure_dir = "results/figures"

os.makedirs(figure_dir, exist_ok=True)


# ------------------------------------------------------------
# 2. LOAD INTEGRATED CUSTOMER DATA
# ------------------------------------------------------------

print("\nLoading integrated customer data...")

df = pd.read_csv(integrated_file)

print("Shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())


# ------------------------------------------------------------
# 3. FIX VALUE SEGMENT CHECK
# ------------------------------------------------------------

print("\nValue segment distribution:")

print(
    df["Value_Segment"].value_counts()
)


# Actual label is "High Value"
# not simply "High".

df["Is_High_Value"] = (
    df["Value_Segment"] == "High Value"
).astype(int)


# ------------------------------------------------------------
# 4. RECREATE STRATEGY COMPARISON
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

    top10_n = max(1, int(n * 0.10))
    top20_n = max(1, int(n * 0.20))

    top10 = temp.head(top10_n)
    top20 = temp.head(top20_n)

    comparison_rows.append({

        "Strategy": strategy_name,

        "Top_10_Count": len(top10),

        "Top_10_Average_Risk":
            top10["Risk_Score"].mean(),

        "Top_10_Average_Value":
            top10["Customer_Value_Score"].mean(),

        "Top_10_High_Value_Percentage":
            top10["Is_High_Value"].mean() * 100,

        "Top_20_Count": len(top20),

        "Top_20_Average_Risk":
            top20["Risk_Score"].mean(),

        "Top_20_Average_Value":
            top20["Customer_Value_Score"].mean(),

        "Top_20_High_Value_Percentage":
            top20["Is_High_Value"].mean() * 100
    })


comparison_df = pd.DataFrame(comparison_rows)


comparison_df.to_csv(
    strategy_file,
    index=False
)


print("\nCorrected strategy comparison:")

print(
    comparison_df.to_string(index=False)
)


# ============================================================
# FIGURE 1
# RISK DISTRIBUTION
# ============================================================

plt.figure(figsize=(10, 6))

sns.histplot(
    df["Risk_Score"],
    bins=40,
    kde=True
)

plt.title(
    "Distribution of Predicted Retention Risk"
)

plt.xlabel(
    "Random Forest Risk Probability"
)

plt.ylabel(
    "Number of Customers"
)

plt.tight_layout()

plt.savefig(
    f"{figure_dir}/01_risk_distribution.png",
    dpi=300
)

plt.close()


print("\nSaved Figure 1")


# ============================================================
# FIGURE 2
# CUSTOMER VALUE DISTRIBUTION
# ============================================================

plt.figure(figsize=(10, 6))

sns.histplot(
    df["Customer_Value_Score"],
    bins=40,
    kde=True
)

plt.title(
    "Distribution of Relative Customer Value Score"
)

plt.xlabel(
    "Customer Value Score (0-100)"
)

plt.ylabel(
    "Number of Customers"
)

plt.tight_layout()

plt.savefig(
    f"{figure_dir}/02_customer_value_distribution.png",
    dpi=300
)

plt.close()


print("Saved Figure 2")


# ============================================================
# FIGURE 3
# RISK VS CUSTOMER VALUE
# ============================================================

plt.figure(figsize=(10, 7))

sns.scatterplot(
    data=df.sample(
        min(5000, len(df)),
        random_state=42
    ),
    x="Customer_Value_Score",
    y="Risk_Score",
    hue="Risk_Value_Quadrant",
    alpha=0.55,
    s=35
)

plt.axvline(
    df["Customer_Value_Score"].median(),
    linestyle="--"
)

plt.axhline(
    df["Risk_Score"].median(),
    linestyle="--"
)

plt.title(
    "Customer Risk vs Relative Customer Value"
)

plt.xlabel(
    "Customer Value Score"
)

plt.ylabel(
    "Predicted Retention Risk"
)

plt.legend(
    title="Customer Segment",
    bbox_to_anchor=(1.05, 1),
    loc="upper left"
)

plt.tight_layout()

plt.savefig(
    f"{figure_dir}/03_risk_vs_value.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print("Saved Figure 3")


# ============================================================
# FIGURE 4
# STRATEGY COMPARISON - AVERAGE RISK
# ============================================================

plot_df = comparison_df[
    comparison_df["Strategy"].isin(
        [
            "Risk Only",
            "Value Only",
            "Risk + Value"
        ]
    )
].copy()


plt.figure(figsize=(9, 6))

sns.barplot(
    data=plot_df,
    x="Strategy",
    y="Top_10_Average_Risk"
)

plt.title(
    "Average Retention Risk Among Top 10% Targeted Customers"
)

plt.xlabel(
    "Targeting Strategy"
)

plt.ylabel(
    "Average Risk Probability"
)

plt.xticks(
    rotation=15
)

plt.tight_layout()

plt.savefig(
    f"{figure_dir}/04_strategy_risk_comparison.png",
    dpi=300
)

plt.close()


print("Saved Figure 4")


# ============================================================
# FIGURE 5
# STRATEGY COMPARISON - CUSTOMER VALUE
# ============================================================

plt.figure(figsize=(9, 6))

sns.barplot(
    data=plot_df,
    x="Strategy",
    y="Top_10_Average_Value"
)

plt.title(
    "Average Customer Value Among Top 10% Targeted Customers"
)

plt.xlabel(
    "Targeting Strategy"
)

plt.ylabel(
    "Average Customer Value Score"
)

plt.xticks(
    rotation=15
)

plt.tight_layout()

plt.savefig(
    f"{figure_dir}/05_strategy_value_comparison.png",
    dpi=300
)

plt.close()


print("Saved Figure 5")


# ============================================================
# FIGURE 6
# HIGH-VALUE CONCENTRATION
# ============================================================

plt.figure(figsize=(9, 6))

sns.barplot(
    data=plot_df,
    x="Strategy",
    y="Top_10_High_Value_Percentage"
)

plt.title(
    "High-Value Customer Concentration in Top 10%"
)

plt.xlabel(
    "Targeting Strategy"
)

plt.ylabel(
    "High-Value Customers (%)"
)

plt.xticks(
    rotation=15
)

plt.tight_layout()

plt.savefig(
    f"{figure_dir}/06_high_value_concentration.png",
    dpi=300
)

plt.close()


print("Saved Figure 6")


# ============================================================
# FIGURE 7
# RISK-VALUE QUADRANT DISTRIBUTION
# ============================================================

quadrant_counts = (
    df["Risk_Value_Quadrant"]
    .value_counts()
    .reset_index()
)

quadrant_counts.columns = [
    "Quadrant",
    "Customers"
]


plt.figure(figsize=(10, 6))

sns.barplot(
    data=quadrant_counts,
    x="Quadrant",
    y="Customers"
)

plt.title(
    "Distribution of Customers Across Risk-Value Quadrants"
)

plt.xlabel(
    "Risk-Value Quadrant"
)

plt.ylabel(
    "Number of Customers"
)

plt.xticks(
    rotation=20
)

plt.tight_layout()

plt.savefig(
    f"{figure_dir}/07_risk_value_quadrants.png",
    dpi=300
)

plt.close()


print("Saved Figure 7")


# ============================================================
# FIGURE 8
# PRIORITY SEGMENT DISTRIBUTION
# ============================================================

priority_counts = (
    df["Priority_Segment"]
    .value_counts()
    .reset_index()
)

priority_counts.columns = [
    "Priority",
    "Customers"
]


plt.figure(figsize=(8, 6))

sns.barplot(
    data=priority_counts,
    x="Priority",
    y="Customers"
)

plt.title(
    "Retention Priority Distribution"
)

plt.xlabel(
    "Priority Segment"
)

plt.ylabel(
    "Number of Customers"
)

plt.tight_layout()

plt.savefig(
    f"{figure_dir}/08_priority_distribution.png",
    dpi=300
)

plt.close()


print("Saved Figure 8")


# ============================================================
# CRITEO UPLIFT ANALYSIS
# ============================================================

print("\nLoading Criteo uplift evaluation...")

try:

    uplift_df = pd.read_csv(
        uplift_file
    )

    print(
        "Uplift evaluation shape:",
        uplift_df.shape
    )

except FileNotFoundError:

    uplift_df = None

    print(
        "Uplift evaluation file not found."
    )


# ============================================================
# FIGURE 9
# CRITEO TOP-K UPLIFT
# ============================================================

if uplift_df is not None:

    print("\nCriteo uplift columns:")

    print(
        uplift_df.columns.tolist()
    )

    # Try to identify the top-k column automatically

    top_k_column = None

    possible_top_k = [
    "Top_K",
    "Top_K_Percentage",
    "Targeting_Percentage",
    "Targeted_Percentage",
    "Percent_Targeted"
    ]

    for col in possible_top_k:

        if col in uplift_df.columns:

            top_k_column = col

            break


    # Identify uplift column

    uplift_column = None

    possible_uplift = [
        "Observed_Uplift",
        "Uplift",
        "Treatment_Control_Uplift",
        "Incremental_Uplift"
    ]

    for col in possible_uplift:

        if col in uplift_df.columns:

            uplift_column = col

            break


    if top_k_column is not None and uplift_column is not None:

        plt.figure(figsize=(10, 6))

        sns.lineplot(
            data=uplift_df,
            x=top_k_column,
            y=uplift_column,
            marker="o"
        )

        plt.title(
            "Observed Uplift Across Targeted Customer Proportions"
        )

        plt.xlabel(
            "Customers Targeted"
        )

        plt.ylabel(
            "Observed Treatment-Control Difference"
        )

        plt.tight_layout()

        plt.savefig(
            f"{figure_dir}/09_criteo_top_k_uplift.png",
            dpi=300
        )

        plt.close()

        print(
            "Saved Figure 9"
        )

    else:

        print(
            "Could not automatically identify uplift columns."
        )


# ============================================================
# FINAL SUMMARY TABLE
# ============================================================

summary = {

    "Total_Customers":
        len(df),

    "Average_Risk":
        df["Risk_Score"].mean(),

    "Average_Value":
        df["Customer_Value_Score"].mean(),

    "High_Value_Customers":
        df["Is_High_Value"].sum(),

    "High_Value_Percentage":
        df["Is_High_Value"].mean() * 100,

    "High_Priority_Customers":
        (
            df["Priority_Segment"]
            == "High Priority"
        ).sum(),

    "High_Risk_High_Value_Customers":
        (
            df["Risk_Value_Quadrant"]
            == "High Risk - High Value"
        ).sum()
}


summary_df = pd.DataFrame(
    [summary]
)


summary_df.to_csv(
    "results/phase8_summary.csv",
    index=False
)


# ============================================================
# PRINT FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("PHASE 8 SUMMARY")
print("=" * 70)

for key, value in summary.items():

    print(
        f"{key}: {value}"
    )


print("\n" + "=" * 70)
print("FIGURES CREATED")
print("=" * 70)

for filename in sorted(
    os.listdir(figure_dir)
):

    print(
        filename
    )


print("\n" + "=" * 70)
print("PHASE 8 COMPLETED SUCCESSFULLY")
print("=" * 70)