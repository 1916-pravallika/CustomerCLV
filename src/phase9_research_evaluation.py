import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# PHASE 9
# RESEARCH QUESTION EVALUATION
# ============================================================

print("=" * 70)
print("PHASE 9 - RESEARCH QUESTION EVALUATION")
print("=" * 70)


# ------------------------------------------------------------
# 1. FILES
# ------------------------------------------------------------

integrated_file = (
    "results/integrated_retention_priorities.csv"
)

uplift_file = (
    "results/criteo_uplift_evaluation.csv"
)

output_strategy = (
    "results/phase9_strategy_evaluation.csv"
)

output_overlap = (
    "results/phase9_overlap_analysis.csv"
)

output_findings = (
    "results/phase9_research_findings.csv"
)

figure_dir = "results/figures"

os.makedirs(figure_dir, exist_ok=True)


# ------------------------------------------------------------
# 2. LOAD BANKING RESULTS
# ------------------------------------------------------------

df = pd.read_csv(
    integrated_file
)

print("\nBanking data:")
print(df.shape)


# ------------------------------------------------------------
# 3. DEFINE STRATEGIES
# ------------------------------------------------------------

strategies = {
    "Risk Only": "Risk_Only_Score",
    "Value Only": "Value_Only_Score",
    "Risk + Value": "Risk_Value_Score"
}


# ------------------------------------------------------------
# 4. CREATE TOP-K CUSTOMER SETS
# ------------------------------------------------------------

strategy_sets = {}


for strategy_name, score_column in strategies.items():

    sorted_df = df.sort_values(
        score_column,
        ascending=False
    )

    top10_n = int(len(df) * 0.10)
    top20_n = int(len(df) * 0.20)

    strategy_sets[
        strategy_name
    ] = {

        "top10":
            set(
                sorted_df
                .head(top10_n)
                ["Customer_ID"]
            ),

        "top20":
            set(
                sorted_df
                .head(top20_n)
                ["Customer_ID"]
            )
    }


# ------------------------------------------------------------
# 5. STRATEGY PERFORMANCE
# ------------------------------------------------------------

strategy_rows = []


for strategy_name, score_column in strategies.items():

    sorted_df = df.sort_values(
        score_column,
        ascending=False
    )

    top10 = sorted_df.head(
        int(len(df) * 0.10)
    )

    top20 = sorted_df.head(
        int(len(df) * 0.20)
    )


    strategy_rows.append({

        "Strategy": strategy_name,

        "Top_10_Average_Risk":
            top10["Risk_Score"].mean(),

        "Top_10_Average_Value":
            top10["Customer_Value_Score"].mean(),

        "Top_10_High_Value_Percentage":
            (
                top10["Value_Segment"]
                == "High Value"
            ).mean() * 100,

        "Top_10_High_Risk_High_Value_Percentage":
            (
                top10["Risk_Value_Quadrant"]
                == "High Risk - High Value"
            ).mean() * 100,

        "Top_20_Average_Risk":
            top20["Risk_Score"].mean(),

        "Top_20_Average_Value":
            top20["Customer_Value_Score"].mean(),

        "Top_20_High_Value_Percentage":
            (
                top20["Value_Segment"]
                == "High Value"
            ).mean() * 100,

        "Top_20_High_Risk_High_Value_Percentage":
            (
                top20["Risk_Value_Quadrant"]
                == "High Risk - High Value"
            ).mean() * 100
    })


strategy_df = pd.DataFrame(
    strategy_rows
)


strategy_df.to_csv(
    output_strategy,
    index=False
)


# ------------------------------------------------------------
# 6. OVERLAP ANALYSIS
# ------------------------------------------------------------

strategy_names = list(
    strategies.keys()
)


overlap_rows = []


for i in range(
    len(strategy_names)
):

    for j in range(
        i + 1,
        len(strategy_names)
    ):

        strategy_a = strategy_names[i]
        strategy_b = strategy_names[j]


        # -----------------------------
        # Top 10%
        # -----------------------------

        set_a_10 = strategy_sets[
            strategy_a
        ]["top10"]

        set_b_10 = strategy_sets[
            strategy_b
        ]["top10"]


        intersection_10 = (
            set_a_10 &
            set_b_10
        )


        union_10 = (
            set_a_10 |
            set_b_10
        )


        jaccard_10 = (
            len(intersection_10)
            / len(union_10)
        )


        # -----------------------------
        # Top 20%
        # -----------------------------

        set_a_20 = strategy_sets[
            strategy_a
        ]["top20"]

        set_b_20 = strategy_sets[
            strategy_b
        ]["top20"]


        intersection_20 = (
            set_a_20 &
            set_b_20
        )


        union_20 = (
            set_a_20 |
            set_b_20
        )


        jaccard_20 = (
            len(intersection_20)
            / len(union_20)
        )


        overlap_rows.append({

            "Strategy_A":
                strategy_a,

            "Strategy_B":
                strategy_b,

            "Top_10_Overlap_Count":
                len(intersection_10),

            "Top_10_Overlap_Percentage":
                len(intersection_10) / 1000 * 100,

            "Top_10_Jaccard_Similarity":
                jaccard_10,

            "Top_20_Overlap_Count":
                len(intersection_20),

            "Top_20_Overlap_Percentage":
                len(intersection_20) / 2000 * 100,

            "Top_20_Jaccard_Similarity":
                jaccard_20
        })


overlap_df = pd.DataFrame(
    overlap_rows
)


overlap_df.to_csv(
    output_overlap,
    index=False
)


# ============================================================
# 7. STRATEGY COMPARISON GRAPH
# ============================================================

plot_df = strategy_df.copy()


plot_long = plot_df[
    [
        "Strategy",
        "Top_10_Average_Risk",
        "Top_10_Average_Value"
    ]
].copy()


# Normalize value so risk and value can be
# visually compared on similar scale.

plot_long[
    "Value_Normalized"
] = (
    plot_long[
        "Top_10_Average_Value"
    ] / 100
)


plot_melt = plot_long.melt(
    id_vars="Strategy",
    value_vars=[
        "Top_10_Average_Risk",
        "Value_Normalized"
    ],
    var_name="Metric",
    value_name="Score"
)


plot_melt["Metric"] = (
    plot_melt["Metric"]
    .replace({
        "Top_10_Average_Risk":
            "Average Risk",

        "Value_Normalized":
            "Average Value / 100"
    })
)


plt.figure(
    figsize=(10, 6)
)


sns.barplot(
    data=plot_melt,
    x="Strategy",
    y="Score",
    hue="Metric"
)


plt.title(
    "Risk and Value Characteristics of Top 10% Targeting"
)

plt.xlabel(
    "Targeting Strategy"
)

plt.ylabel(
    "Normalized Score"
)

plt.xticks(
    rotation=15
)

plt.tight_layout()


plt.savefig(
    f"{figure_dir}/10_final_strategy_comparison.png",
    dpi=300
)


plt.close()


# ============================================================
# 8. OVERLAP HEATMAP
# ============================================================

overlap_matrix = pd.DataFrame(
    index=strategy_names,
    columns=strategy_names,
    dtype=float
)


for strategy in strategy_names:

    overlap_matrix.loc[
        strategy,
        strategy
    ] = 100.0


for _, row in overlap_df.iterrows():

    a = row["Strategy_A"]
    b = row["Strategy_B"]

    overlap = row[
        "Top_10_Overlap_Percentage"
    ]

    overlap_matrix.loc[a, b] = overlap
    overlap_matrix.loc[b, a] = overlap


plt.figure(
    figsize=(8, 7)
)


sns.heatmap(
    overlap_matrix,
    annot=True,
    fmt=".1f",
    square=True
)


plt.title(
    "Top 10% Customer Selection Overlap"
)

plt.tight_layout()


plt.savefig(
    f"{figure_dir}/11_strategy_overlap_heatmap.png",
    dpi=300
)


plt.close()


# ============================================================
# 9. RISK-VALUE QUADRANT GRAPH
# ============================================================

quadrant_order = [
    "High Risk - High Value",
    "High Risk - Lower Value",
    "Lower Risk - High Value",
    "Lower Risk - Lower Value"
]


quadrant_df = (
    df["Risk_Value_Quadrant"]
    .value_counts()
    .reindex(quadrant_order)
    .fillna(0)
    .reset_index()
)


quadrant_df.columns = [
    "Quadrant",
    "Customers"
]


quadrant_df[
    "Percentage"
] = (
    quadrant_df["Customers"]
    / len(df)
    * 100
)


plt.figure(
    figsize=(10, 6)
)


sns.barplot(
    data=quadrant_df,
    x="Quadrant",
    y="Percentage"
)


plt.title(
    "Customer Distribution by Risk-Value Segment"
)

plt.xlabel(
    "Risk-Value Segment"
)

plt.ylabel(
    "Customers (%)"
)

plt.xticks(
    rotation=20
)

plt.tight_layout()


plt.savefig(
    f"{figure_dir}/12_risk_value_segment_percentage.png",
    dpi=300
)


plt.close()


# ============================================================
# 10. CRITEO UPLIFT SUMMARY
# ============================================================

uplift_df = pd.read_csv(
    uplift_file
)


uplift_summary = uplift_df[
    [
        "Targeted_Percentage",
        "Treatment_Conversion_Rate",
        "Control_Conversion_Rate",
        "Observed_Uplift",
        "Incremental_Conversions"
    ]
].copy()


uplift_summary.to_csv(
    "results/phase9_criteo_uplift_summary.csv",
    index=False
)


# ============================================================
# 11. UPLIFT GRAPH
# ============================================================

plt.figure(
    figsize=(10, 6)
)


sns.lineplot(
    data=uplift_df,
    x="Targeted_Percentage",
    y="Observed_Uplift",
    marker="o"
)


plt.title(
    "Observed Uplift Across Criteo Targeting Levels"
)

plt.xlabel(
    "Targeted Customer Percentage"
)

plt.ylabel(
    "Observed Treatment-Control Difference"
)

plt.tight_layout()


plt.savefig(
    f"{figure_dir}/13_criteo_observed_uplift.png",
    dpi=300
)


plt.close()


# ============================================================
# 12. RESEARCH FINDINGS TABLE
# ============================================================

risk_only = strategy_df[
    strategy_df["Strategy"] == "Risk Only"
].iloc[0]


value_only = strategy_df[
    strategy_df["Strategy"] == "Value Only"
].iloc[0]


risk_value = strategy_df[
    strategy_df["Strategy"] == "Risk + Value"
].iloc[0]


findings = [

    {
        "Finding":
            "Risk-only targeting concentrates higher-risk customers.",

        "Evidence":
            f"Top 10% average risk = "
            f"{risk_only['Top_10_Average_Risk']:.4f}",

        "Interpretation":
            "Risk modeling identifies customers with stronger predicted retention-risk behavior."
    },

    {
        "Finding":
            "Value-only targeting concentrates high-value customers.",

        "Evidence":
            f"Top 10% average value = "
            f"{value_only['Top_10_Average_Value']:.2f}; "
            f"high-value concentration = "
            f"{value_only['Top_10_High_Value_Percentage']:.1f}%",

        "Interpretation":
            "Value scoring identifies customers with higher relative customer value."
    },

    {
        "Finding":
            "Risk and value provide complementary targeting information.",

        "Evidence":
            f"Risk + Value top 10%: "
            f"risk = {risk_value['Top_10_Average_Risk']:.4f}, "
            f"value = {risk_value['Top_10_Average_Value']:.2f}",

        "Interpretation":
            "Combining the dimensions creates a balanced targeting population."
    },

    {
        "Finding":
            "High-risk/high-value customers form a substantial segment.",

        "Evidence":
            f"{len(df[df['Risk_Value_Quadrant'] == 'High Risk - High Value'])} "
            f"customers "
            f"({len(df[df['Risk_Value_Quadrant'] == 'High Risk - High Value']) / len(df) * 100:.2f}%).",

        "Interpretation":
            "This segment can be prioritized when both retention risk and customer value matter."
    },

    {
        "Finding":
            "External uplift modeling demonstrates treatment-response heterogeneity.",

        "Evidence":
            "Criteo targeting analysis shows different observed treatment-control differences across uplift-ranked groups.",

        "Interpretation":
            "Treatment responsiveness can add a decision dimension when valid treatment/control data are available."
    },

    {
        "Finding":
            "Individual banking uplift cannot be directly estimated from the available banking data.",

        "Evidence":
            "The banking dataset does not contain randomized treatment/control outcomes.",

        "Interpretation":
            "Criteo uplift scores should not be assigned directly to banking customers."
    }
]


findings_df = pd.DataFrame(
    findings
)


findings_df.to_csv(
    output_findings,
    index=False
)


# ============================================================
# 13. PRINT RESULTS
# ============================================================

print("\n" + "=" * 70)
print("STRATEGY EVALUATION")
print("=" * 70)

print(
    strategy_df.to_string(index=False)
)


print("\n" + "=" * 70)
print("STRATEGY OVERLAP")
print("=" * 70)

print(
    overlap_df.to_string(index=False)
)


print("\n" + "=" * 70)
print("CRITEO UPLIFT SUMMARY")
print("=" * 70)

print(
    uplift_summary.to_string(index=False)
)


print("\n" + "=" * 70)
print("RESEARCH FINDINGS")
print("=" * 70)

for _, row in findings_df.iterrows():

    print(
        "\nFinding:",
        row["Finding"]
    )

    print(
        "Evidence:",
        row["Evidence"]
    )

    print(
        "Interpretation:",
        row["Interpretation"]
    )


print("\n" + "=" * 70)
print("PHASE 9 COMPLETED")
print("=" * 70)

print("\nFiles created:")

print(
    output_strategy
)

print(
    output_overlap
)

print(
    output_findings
)

print(
    "results/phase9_criteo_uplift_summary.csv"
)

print("\nFigures created:")

print(
    "10_final_strategy_comparison.png"
)

print(
    "11_strategy_overlap_heatmap.png"
)

print(
    "12_risk_value_segment_percentage.png"
)

print(
    "13_criteo_observed_uplift.png"
)