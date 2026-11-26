import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score


# ============================================================
# 1. SETTINGS
# ============================================================

DATA_PATH = "data/criteo_uplift.csv"
RESULTS_DIR = "results"

os.makedirs(RESULTS_DIR, exist_ok=True)

RANDOM_STATE = 42

FEATURES = [
    f"f{i}" for i in range(12)
]


# ============================================================
# 2. LOAD DATA
# ============================================================

print("=" * 70)
print("CRITEO UPLIFT MODEL")
print("=" * 70)

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

print(f"Original shape: {df.shape}")


# ============================================================
# 3. REMOVE DUPLICATES
# ============================================================

duplicate_count = df.duplicated().sum()

print(f"\nDuplicate rows found: {duplicate_count}")

df = df.drop_duplicates().reset_index(drop=True)

print(f"Shape after removing duplicates: {df.shape}")


# ============================================================
# 4. BASIC VALIDATION
# ============================================================

required_columns = FEATURES + [
    "treatment",
    "conversion"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


print("\nTreatment distribution:")

print(
    df["treatment"].value_counts()
)


print("\nConversion distribution:")

print(
    df["conversion"].value_counts()
)


# ============================================================
# 5. DEFINE X, TREATMENT AND OUTCOME
# ============================================================

X = df[FEATURES]

T = df["treatment"]

Y = df["conversion"]


# ============================================================
# 6. TRAIN / TEST SPLIT
# ============================================================

print("\nCreating train/test split...")

# We stratify using the combined treatment + outcome
# to preserve both treatment groups and rare conversions.

stratify_key = (
    T.astype(str)
    + "_"
    + Y.astype(str)
)

X_train, X_test, T_train, T_test, Y_train, Y_test = (
    train_test_split(
        X,
        T,
        Y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=stratify_key
    )
)

print(f"Training rows: {len(X_train)}")
print(f"Testing rows : {len(X_test)}")


print("\nTraining treatment distribution:")

print(
    T_train.value_counts()
)


print("\nTesting treatment distribution:")

print(
    T_test.value_counts()
)


# ============================================================
# 7. CREATE TREATMENT AND CONTROL DATASETS
# ============================================================

train_treatment_mask = T_train == 1
train_control_mask = T_train == 0

X_train_treatment = X_train.loc[train_treatment_mask]
Y_train_treatment = Y_train.loc[train_treatment_mask]

X_train_control = X_train.loc[train_control_mask]
Y_train_control = Y_train.loc[train_control_mask]


print("\nTraining groups:")

print(
    f"Treatment rows: {len(X_train_treatment)}"
)

print(
    f"Control rows  : {len(X_train_control)}"
)

print(
    f"Treatment conversions: {Y_train_treatment.sum()}"
)

print(
    f"Control conversions  : {Y_train_control.sum()}"
)


# ============================================================
# 8. TRAIN CONTROL MODEL
# ============================================================

print("\nTraining control model...")

control_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_leaf=20,
    class_weight="balanced",
    random_state=RANDOM_STATE,
    n_jobs=-1
)

control_model.fit(
    X_train_control,
    Y_train_control
)


# ============================================================
# 9. TRAIN TREATMENT MODEL
# ============================================================

print("Training treatment model...")

treatment_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_leaf=20,
    class_weight="balanced",
    random_state=RANDOM_STATE,
    n_jobs=-1
)

treatment_model.fit(
    X_train_treatment,
    Y_train_treatment
)


# ============================================================
# 10. PREDICT CONVERSION PROBABILITY
# ============================================================

print("\nGenerating predictions...")

control_probability = (
    control_model
    .predict_proba(X_test)[:, 1]
)

treatment_probability = (
    treatment_model
    .predict_proba(X_test)[:, 1]
)


# ============================================================
# 11. CALCULATE INDIVIDUAL UPLIFT
# ============================================================

uplift = (
    treatment_probability
    - control_probability
)


# ============================================================
# 12. CREATE RESULTS DATAFRAME
# ============================================================

results = X_test.copy()

results["Treatment"] = T_test.values

results["Actual_Conversion"] = Y_test.values

results["Predicted_Control_Probability"] = (
    control_probability
)

results["Predicted_Treatment_Probability"] = (
    treatment_probability
)

results["Uplift_Score"] = uplift


# ============================================================
# 13. UPLIFT CATEGORIES
# ============================================================

def classify_uplift(value):

    if value > 0.01:
        return "High Positive Uplift"

    elif value > 0:
        return "Positive Uplift"

    elif value == 0:
        return "Zero Uplift"

    else:
        return "Negative Uplift"


results["Uplift_Category"] = (
    results["Uplift_Score"]
    .apply(classify_uplift)
)


# ============================================================
# 14. ROC-AUC
# ============================================================

print("\nCalculating ROC-AUC...")

control_auc = roc_auc_score(
    Y_test[T_test == 0],
    control_probability[T_test.values == 0]
)

treatment_auc = roc_auc_score(
    Y_test[T_test == 1],
    treatment_probability[T_test.values == 1]
)

print(
    f"Control Model ROC-AUC   : {control_auc:.4f}"
)

print(
    f"Treatment Model ROC-AUC : {treatment_auc:.4f}"
)


# ============================================================
# 15. UPLIFT DISTRIBUTION
# ============================================================

print("\nUplift Distribution:")

print(
    results["Uplift_Score"].describe()
)


positive_count = (
    results["Uplift_Score"] > 0
).sum()

negative_count = (
    results["Uplift_Score"] < 0
).sum()

zero_count = (
    results["Uplift_Score"] == 0
).sum()

print(
    f"\nPositive uplift customers: {positive_count}"
)

print(
    f"Negative uplift customers: {negative_count}"
)

print(
    f"Zero uplift customers    : {zero_count}"
)


# ============================================================
# 16. CONVERSION RATE BY UPLIFT GROUP
# ============================================================

print("\nConversion rate by uplift category:")

uplift_group_summary = (
    results
    .groupby("Uplift_Category")
    .agg(
        Customers=("Actual_Conversion", "count"),
        Conversions=("Actual_Conversion", "sum"),
        Conversion_Rate=("Actual_Conversion", "mean"),
        Average_Uplift=("Uplift_Score", "mean")
    )
    .reset_index()
)

print(
    uplift_group_summary
)


# ============================================================
# 17. UPLIFT DECILES
# ============================================================

print("\nCreating uplift deciles...")

results["Uplift_Decile"] = pd.qcut(
    results["Uplift_Score"],
    q=10,
    labels=False,
    duplicates="drop"
)

# Highest uplift = Decile 10
results["Uplift_Decile"] = (
    results["Uplift_Decile"] + 1
)

decile_summary = (
    results
    .groupby("Uplift_Decile")
    .agg(
        Customers=("Actual_Conversion", "count"),
        Conversions=("Actual_Conversion", "sum"),
        Conversion_Rate=("Actual_Conversion", "mean"),
        Average_Uplift=("Uplift_Score", "mean")
    )
    .reset_index()
    .sort_values(
        "Uplift_Decile",
        ascending=False
    )
)

print(decile_summary)


# ============================================================
# 18. TOP-K TARGETING PERFORMANCE
# ============================================================

print("\nTop-K targeting performance:")

results_sorted = results.sort_values(
    "Uplift_Score",
    ascending=False
).reset_index(drop=True)

total_customers = len(results_sorted)

overall_conversion_rate = (
    results_sorted["Actual_Conversion"].mean()
)

top_k_values = [
    0.05,
    0.10,
    0.20,
    0.30,
    0.50
]

top_k_rows = []

for percentage in top_k_values:

    k = int(
        total_customers * percentage
    )

    top_customers = (
        results_sorted.iloc[:k]
    )

    top_conversion_rate = (
        top_customers["Actual_Conversion"]
        .mean()
    )

    incremental_conversion_rate = (
        top_conversion_rate
        - overall_conversion_rate
    )

    top_k_rows.append({
        "Top_K_Percentage": percentage * 100,
        "Customers_Targeted": k,
        "Conversion_Rate": top_conversion_rate,
        "Overall_Conversion_Rate": overall_conversion_rate,
        "Incremental_Conversion_Rate":
            incremental_conversion_rate
    })


top_k_summary = pd.DataFrame(
    top_k_rows
)

print(top_k_summary)


# ============================================================
# 19. SIMPLE QINI-STYLE CURVE
# ============================================================

print("\nCalculating Qini-style uplift values...")

qini_rows = []

sorted_df = results.sort_values(
    "Uplift_Score",
    ascending=False
).reset_index(drop=True)

n_treatment = (
    (sorted_df["Treatment"] == 1).sum()
)

n_control = (
    (sorted_df["Treatment"] == 0).sum()
)

cum_treatment = 0
cum_control = 0

for i in range(len(sorted_df)):

    treatment_value = (
        sorted_df.loc[i, "Treatment"]
    )

    conversion_value = (
        sorted_df.loc[i, "Actual_Conversion"]
    )

    if treatment_value == 1:

        cum_treatment += conversion_value

    else:

        cum_control += conversion_value

    current_n_treatment = (
        (sorted_df.iloc[:i + 1]["Treatment"] == 1)
        .sum()
    )

    current_n_control = (
        (sorted_df.iloc[:i + 1]["Treatment"] == 0)
        .sum()
    )

    if (
        current_n_treatment > 0
        and current_n_control > 0
    ):

        incremental_gain = (
            cum_treatment
            - (
                cum_control
                * current_n_treatment
                / current_n_control
            )
        )

    else:

        incremental_gain = 0

    qini_rows.append({
        "Rank": i + 1,
        "Cumulative_Treatment": cum_treatment,
        "Cumulative_Control": cum_control,
        "Incremental_Gain": incremental_gain
    })


qini_curve = pd.DataFrame(
    qini_rows
)


# ============================================================
# 20. SAVE RESULTS
# ============================================================

print("\nSaving results...")

results.to_csv(
    f"{RESULTS_DIR}/criteo_uplift_predictions.csv",
    index=False
)

uplift_group_summary.to_csv(
    f"{RESULTS_DIR}/criteo_uplift_group_summary.csv",
    index=False
)

decile_summary.to_csv(
    f"{RESULTS_DIR}/criteo_uplift_decile_summary.csv",
    index=False
)

top_k_summary.to_csv(
    f"{RESULTS_DIR}/criteo_top_k_targeting.csv",
    index=False
)

qini_curve.to_csv(
    f"{RESULTS_DIR}/criteo_qini_curve.csv",
    index=False
)


# ============================================================
# 21. MODEL SUMMARY
# ============================================================

model_summary = pd.DataFrame({
    "Metric": [
        "Original Rows",
        "Rows After Duplicate Removal",
        "Control Rows",
        "Treatment Rows",
        "Control Conversions",
        "Treatment Conversions",
        "Control ROC-AUC",
        "Treatment ROC-AUC",
        "Mean Uplift",
        "Median Uplift",
        "Positive Uplift Count",
        "Negative Uplift Count",
        "Zero Uplift Count"
    ],
    "Value": [
        500000,
        len(df),
        (T == 0).sum(),
        (T == 1).sum(),
        Y[T == 0].sum(),
        Y[T == 1].sum(),
        control_auc,
        treatment_auc,
        results["Uplift_Score"].mean(),
        results["Uplift_Score"].median(),
        positive_count,
        negative_count,
        zero_count
    ]
})

model_summary.to_csv(
    f"{RESULTS_DIR}/criteo_uplift_model_summary.csv",
    index=False
)


# ============================================================
# 22. COMPLETION
# ============================================================

print("\n" + "=" * 70)
print("PHASE 6B COMPLETED")
print("=" * 70)

print("\nGenerated files:")

print(
    "results/criteo_uplift_predictions.csv"
)

print(
    "results/criteo_uplift_group_summary.csv"
)

print(
    "results/criteo_uplift_decile_summary.csv"
)

print(
    "results/criteo_top_k_targeting.csv"
)

print(
    "results/criteo_qini_curve.csv"
)

print(
    "results/criteo_uplift_model_summary.csv"
)

print("\nDone.")