import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. SETTINGS
# ============================================================

INPUT_PATH = "results/criteo_uplift_predictions.csv"
RESULTS_DIR = "results"

os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# 2. LOAD PREDICTIONS
# ============================================================

print("=" * 70)
print("CRITEO UPLIFT EVALUATION")
print("=" * 70)

print("\nLoading uplift predictions...")

df = pd.read_csv(INPUT_PATH)

print(f"Rows loaded: {len(df)}")


# ============================================================
# 3. SORT BY PREDICTED UPLIFT
# ============================================================

df = df.sort_values(
    "Uplift_Score",
    ascending=False
).reset_index(drop=True)


# ============================================================
# 4. CREATE RANK / TARGETING PERCENTAGE
# ============================================================

df["Rank"] = np.arange(1, len(df) + 1)

df["Targeted_Percentage"] = (
    df["Rank"] / len(df) * 100
)


# ============================================================
# 5. CUMULATIVE TREATMENT / CONTROL COUNTS
# ============================================================

df["Treatment_Flag"] = (
    df["Treatment"] == 1
).astype(int)

df["Control_Flag"] = (
    df["Treatment"] == 0
).astype(int)

df["Treatment_Conversion"] = (
    df["Treatment_Flag"]
    * df["Actual_Conversion"]
)

df["Control_Conversion"] = (
    df["Control_Flag"]
    * df["Actual_Conversion"]
)


df["Cumulative_Treatment"] = (
    df["Treatment_Flag"]
    .cumsum()
)

df["Cumulative_Control"] = (
    df["Control_Flag"]
    .cumsum()
)

df["Cumulative_Treatment_Conversions"] = (
    df["Treatment_Conversion"]
    .cumsum()
)

df["Cumulative_Control_Conversions"] = (
    df["Control_Conversion"]
    .cumsum()
)


# ============================================================
# 6. CALCULATE QINI-STYLE INCREMENTAL GAIN
# ============================================================

incremental_gain = []

for i in range(len(df)):

    n_treatment = df.loc[
        i,
        "Cumulative_Treatment"
    ]

    n_control = df.loc[
        i,
        "Cumulative_Control"
    ]

    treatment_conversions = df.loc[
        i,
        "Cumulative_Treatment_Conversions"
    ]

    control_conversions = df.loc[
        i,
        "Cumulative_Control_Conversions"
    ]

    if n_treatment > 0 and n_control > 0:

        gain = (
            treatment_conversions
            -
            (
                control_conversions
                * n_treatment
                / n_control
            )
        )

    else:

        gain = 0

    incremental_gain.append(gain)


df["Incremental_Gain"] = incremental_gain


# ============================================================
# 7. QINI EVALUATION TABLE
# ============================================================

targeting_levels = [
    0.01,
    0.05,
    0.10,
    0.20,
    0.30,
    0.50
]

evaluation_rows = []


for percentage in targeting_levels:

    k = int(
        len(df) * percentage
    )

    targeted = df.iloc[:k]

    treatment_group = targeted[
        targeted["Treatment"] == 1
    ]

    control_group = targeted[
        targeted["Treatment"] == 0
    ]

    treatment_count = len(
        treatment_group
    )

    control_count = len(
        control_group
    )

    treatment_conversions = (
        treatment_group["Actual_Conversion"]
        .sum()
    )

    control_conversions = (
        control_group["Actual_Conversion"]
        .sum()
    )

    if treatment_count > 0:

        treatment_rate = (
            treatment_conversions
            / treatment_count
        )

    else:

        treatment_rate = np.nan

    if control_count > 0:

        control_rate = (
            control_conversions
            / control_count
        )

    else:

        control_rate = np.nan

    observed_uplift = (
        treatment_rate
        - control_rate
    )

    # Qini-style incremental conversions
    expected_control_conversions = (
        control_conversions
        * treatment_count
        / control_count
        if control_count > 0
        else np.nan
    )

    incremental_conversions = (
        treatment_conversions
        - expected_control_conversions
        if control_count > 0
        else np.nan
    )

    evaluation_rows.append({

        "Targeted_Percentage":
            percentage * 100,

        "Customers_Targeted":
            k,

        "Treatment_Customers":
            treatment_count,

        "Control_Customers":
            control_count,

        "Treatment_Conversions":
            treatment_conversions,

        "Control_Conversions":
            control_conversions,

        "Treatment_Conversion_Rate":
            treatment_rate,

        "Control_Conversion_Rate":
            control_rate,

        "Observed_Uplift":
            observed_uplift,

        "Incremental_Conversions":
            incremental_conversions
    })


evaluation_table = pd.DataFrame(
    evaluation_rows
)


# ============================================================
# 8. CALCULATE QINI COEFFICIENT
# ============================================================

x = df["Rank"].values

y = df["Incremental_Gain"].values

qini_coefficient = np.trapezoid(
    y,
    x
)


# ============================================================
# 9. RANDOM BASELINE
# ============================================================

total_treatment = (
    df["Treatment"] == 1
).sum()

total_control = (
    df["Treatment"] == 0
).sum()

total_treatment_conversions = (
    df.loc[
        df["Treatment"] == 1,
        "Actual_Conversion"
    ].sum()
)

total_control_conversions = (
    df.loc[
        df["Treatment"] == 0,
        "Actual_Conversion"
    ].sum()
)


overall_treatment_rate = (
    total_treatment_conversions
    / total_treatment
)

overall_control_rate = (
    total_control_conversions
    / total_control
)


overall_uplift = (
    overall_treatment_rate
    - overall_control_rate
)


# ============================================================
# 10. RANDOM BASELINE QINI CURVE
# ============================================================

df["Random_Baseline"] = (
    df["Rank"]
    * overall_uplift
    * (
        total_treatment
        / len(df)
    )
)


# ============================================================
# 11. PRINT RESULTS
# ============================================================

print("\n" + "=" * 70)
print("QINI-STYLE EVALUATION")
print("=" * 70)

print(
    f"\nQini coefficient: "
    f"{qini_coefficient:.4f}"
)

print(
    f"\nOverall treatment conversion rate: "
    f"{overall_treatment_rate:.6f}"
)

print(
    f"Overall control conversion rate: "
    f"{overall_control_rate:.6f}"
)

print(
    f"Overall observed uplift: "
    f"{overall_uplift:.6f}"
)


print("\nTargeting Evaluation:")

display_table = evaluation_table.copy()

for column in [
    "Treatment_Conversion_Rate",
    "Control_Conversion_Rate",
    "Observed_Uplift"
]:

    display_table[column] = (
        display_table[column]
        .map(lambda x: f"{x:.6f}")
    )

display_table[
    "Incremental_Conversions"
] = (
    display_table[
        "Incremental_Conversions"
    ]
    .map(lambda x: f"{x:.2f}")
)

print(display_table.to_string(index=False))


# ============================================================
# 12. SAVE EVALUATION TABLE
# ============================================================

evaluation_table.to_csv(
    f"{RESULTS_DIR}/criteo_uplift_evaluation.csv",
    index=False
)


# ============================================================
# 13. SAVE QINI CURVE DATA
# ============================================================

qini_output = df[
    [
        "Rank",
        "Targeted_Percentage",
        "Uplift_Score",
        "Incremental_Gain",
        "Random_Baseline"
    ]
]

qini_output.to_csv(
    f"{RESULTS_DIR}/criteo_qini_evaluation_curve.csv",
    index=False
)


# ============================================================
# 14. CREATE QINI PLOT
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(
    df["Targeted_Percentage"],
    df["Incremental_Gain"],
    label="Uplift model"
)

plt.plot(
    df["Targeted_Percentage"],
    df["Random_Baseline"],
    linestyle="--",
    label="Random baseline"
)

plt.axhline(
    y=0,
    linestyle=":"
)

plt.xlabel(
    "Percentage of customers targeted"
)

plt.ylabel(
    "Cumulative incremental conversions"
)

plt.title(
    "Qini-Style Uplift Curve"
)

plt.legend()

plt.grid(
    True,
    alpha=0.3
)

plt.tight_layout()

plot_path = (
    f"{RESULTS_DIR}/criteo_qini_curve.png"
)

plt.savefig(
    plot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 15. CREATE TOP-K BAR CHART
# ============================================================

plt.figure(figsize=(9, 6))

plt.bar(
    evaluation_table[
        "Targeted_Percentage"
    ].astype(str),
    evaluation_table[
        "Observed_Uplift"
    ]
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.xlabel(
    "Top percentage of customers targeted"
)

plt.ylabel(
    "Observed treatment-control conversion difference"
)

plt.title(
    "Observed Uplift by Targeting Level"
)

plt.tight_layout()

bar_path = (
    f"{RESULTS_DIR}/criteo_top_k_uplift.png"
)

plt.savefig(
    bar_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 16. SAVE SUMMARY
# ============================================================

summary = pd.DataFrame({
    "Metric": [
        "Qini_Coefficient",
        "Overall_Treatment_Conversion_Rate",
        "Overall_Control_Conversion_Rate",
        "Overall_Observed_Uplift",
        "Top_1pct_Incremental_Conversions",
        "Top_5pct_Incremental_Conversions",
        "Top_10pct_Incremental_Conversions",
        "Top_20pct_Incremental_Conversions",
        "Top_30pct_Incremental_Conversions",
        "Top_50pct_Incremental_Conversions"
    ],

    "Value": [
        qini_coefficient,
        overall_treatment_rate,
        overall_control_rate,
        overall_uplift,
        evaluation_table.iloc[0][
            "Incremental_Conversions"
        ],
        evaluation_table.iloc[1][
            "Incremental_Conversions"
        ],
        evaluation_table.iloc[2][
            "Incremental_Conversions"
        ],
        evaluation_table.iloc[3][
            "Incremental_Conversions"
        ],
        evaluation_table.iloc[4][
            "Incremental_Conversions"
        ],
        evaluation_table.iloc[5][
            "Incremental_Conversions"
        ]
    ]
})

summary.to_csv(
    f"{RESULTS_DIR}/criteo_uplift_evaluation_summary.csv",
    index=False
)


# ============================================================
# 17. COMPLETION
# ============================================================

print("\n" + "=" * 70)
print("PHASE 6C COMPLETED")
print("=" * 70)

print("\nGenerated files:")

print(
    "results/criteo_uplift_evaluation.csv"
)

print(
    "results/criteo_qini_evaluation_curve.csv"
)

print(
    "results/criteo_uplift_evaluation_summary.csv"
)

print(
    "results/criteo_qini_curve.png"
)

print(
    "results/criteo_top_k_uplift.png"
)

print("\nDone.")