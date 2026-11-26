# ============================================================
# PHASE 6 - TWO-MODEL UPLIFT
# Customer Retention Analytics
# ============================================================

import os
import warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "data/criteo_uplift.csv"

PREDICTIONS_PATH = (
    "results/criteo_two_model_uplift_predictions.csv"
)

SUMMARY_PATH = (
    "results/criteo_two_model_uplift_summary.csv"
)

TOP_K_PATH = (
    "results/criteo_two_model_top_k.csv"
)

DECILE_PATH = (
    "results/criteo_two_model_decile_summary.csv"
)

QINI_PATH = (
    "results/criteo_two_model_qini.csv"
)

MODEL_RESULTS_PATH = (
    "results/criteo_two_model_model_results.csv"
)

RANDOM_STATE = 42


# ============================================================
# CREATE RESULTS DIRECTORY
# ============================================================

os.makedirs("results", exist_ok=True)


print("=" * 70)
print("PHASE 6 - TWO-MODEL UPLIFT")
print("=" * 70)


# ============================================================
# 1. LOAD CRITEO DATA
# ============================================================

print("\nLoading Criteo uplift dataset...")

df = pd.read_csv(
    DATA_PATH
)

print(
    "Original dataset shape:",
    df.shape
)

print("\nColumns:")
print(df.columns.tolist())


# ============================================================
# 2. CHECK REQUIRED COLUMNS
# ============================================================

required_columns = [
    "treatment",
    "conversion"
]

for column in required_columns:

    if column not in df.columns:

        raise ValueError(
            f"Required column '{column}' "
            "was not found in the Criteo dataset."
        )


# ============================================================
# 3. REMOVE DUPLICATES
# ============================================================

print("\nChecking duplicate records...")

duplicate_count = df.duplicated().sum()

print(
    "Duplicate rows:",
    duplicate_count
)

if duplicate_count > 0:

    df = df.drop_duplicates().reset_index(
        drop=True
    )

    print(
        "Shape after removing duplicates:",
        df.shape
    )


# ============================================================
# 4. DEFINE FEATURES
# ============================================================

# Criteo features:
#
# f0 ... f11 = customer/context features
#
# treatment = treatment indicator
#
# conversion = outcome

feature_columns = [
    f"f{i}"
    for i in range(12)
    if f"f{i}" in df.columns
]


if len(feature_columns) == 0:

    raise ValueError(
        "Criteo feature columns f0-f11 "
        "were not found."
    )


print("\nFeatures used:")

print(
    feature_columns
)


# ============================================================
# 5. PREPARE FEATURES
# ============================================================

X = df[
    feature_columns
].copy()

T = df[
    "treatment"
].astype(int)

Y = df[
    "conversion"
].astype(int)


# ============================================================
# 6. HANDLE MISSING VALUES
# ============================================================

print("\nChecking missing values...")

for column in feature_columns:

    if X[column].isnull().any():

        X[column] = X[column].fillna(
            X[column].median()
        )


print(
    "Missing values:",
    X.isnull().sum().sum()
)


# ============================================================
# 7. DISPLAY TREATMENT DISTRIBUTION
# ============================================================

print("\nTreatment distribution:")

print(
    T.value_counts()
    .sort_index()
)


print("\nTreatment percentages:")

print(
    T.value_counts(
        normalize=True
    )
    .sort_index()
    * 100
)


# ============================================================
# 8. DISPLAY CONVERSION DISTRIBUTION
# ============================================================

print("\nConversion distribution:")

print(
    Y.value_counts()
    .sort_index()
)


print("\nConversion rate:")

print(
    Y.mean()
)


# ============================================================
# 9. SPLIT DATA
# ============================================================

print("\nSplitting data into train and test sets...")


# Stratify using treatment + outcome combination.
stratification_variable = (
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
        stratify=stratification_variable
    )
)


print(
    "Training rows:",
    len(X_train)
)

print(
    "Testing rows:",
    len(X_test)
)


# ============================================================
# 10. SPLIT TRAINING DATA INTO TREATMENT / CONTROL
# ============================================================

print("\nSeparating treatment and control groups...")


treatment_train_mask = (
    T_train == 1
)

control_train_mask = (
    T_train == 0
)


X_treatment = X_train[
    treatment_train_mask
]

Y_treatment = Y_train[
    treatment_train_mask
]


X_control = X_train[
    control_train_mask
]

Y_control = Y_train[
    control_train_mask
]


print(
    "\nTreatment training rows:",
    len(X_treatment)
)

print(
    "Control training rows:",
    len(X_control)
)


print(
    "\nTreatment conversions:",
    Y_treatment.sum()
)

print(
    "Control conversions:",
    Y_control.sum()
)


# ============================================================
# 11. TRAIN TREATMENT MODEL
# ============================================================

print("\n" + "=" * 70)
print("TRAINING TREATMENT MODEL")
print("=" * 70)


treatment_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_leaf=20,
    class_weight="balanced",
    random_state=RANDOM_STATE,
    n_jobs=-1
)


treatment_model.fit(
    X_treatment,
    Y_treatment
)


print(
    "Treatment model training completed."
)


# ============================================================
# 12. TRAIN CONTROL MODEL
# ============================================================

print("\n" + "=" * 70)
print("TRAINING CONTROL MODEL")
print("=" * 70)


control_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_leaf=20,
    class_weight="balanced",
    random_state=RANDOM_STATE,
    n_jobs=-1
)


control_model.fit(
    X_control,
    Y_control
)


print(
    "Control model training completed."
)


# ============================================================
# 13. PREDICT TREATMENT RESPONSE
# ============================================================

print("\nGenerating treatment-response predictions...")


p_treatment = (
    treatment_model
    .predict_proba(X_test)[:, 1]
)


# ============================================================
# 14. PREDICT CONTROL RESPONSE
# ============================================================

print("Generating control-response predictions...")


p_control = (
    control_model
    .predict_proba(X_test)[:, 1]
)


# ============================================================
# 15. CALCULATE INDIVIDUAL UPLIFT
# ============================================================

# Uplift:
#
# P(conversion | treatment, X)
# -
# P(conversion | control, X)

uplift = (
    p_treatment
    - p_control
)


print("\nUplift predictions generated.")


# ============================================================
# 16. MODEL AUC
# ============================================================

treatment_test_mask = (
    T_test == 1
)

control_test_mask = (
    T_test == 0
)


if (
    Y_test[treatment_test_mask].nunique()
    > 1
):

    treatment_auc = roc_auc_score(
        Y_test[treatment_test_mask],
        p_treatment[treatment_test_mask]
    )

else:

    treatment_auc = np.nan


if (
    Y_test[control_test_mask].nunique()
    > 1
):

    control_auc = roc_auc_score(
        Y_test[control_test_mask],
        p_control[control_test_mask]
    )

else:

    control_auc = np.nan


print("\nTreatment model ROC-AUC:")

print(
    f"{treatment_auc:.4f}"
)


print("\nControl model ROC-AUC:")

print(
    f"{control_auc:.4f}"
)


# ============================================================
# 17. CREATE UPLIFT PREDICTION DATAFRAME
# ============================================================

uplift_df = pd.DataFrame(
    {
        "Treatment": T_test.values,

        "Actual_Conversion":
            Y_test.values,

        "Treatment_Probability":
            p_treatment,

        "Control_Probability":
            p_control,

        "Uplift":
            uplift
    }
)


# ============================================================
# 18. UPLIFT DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("UPLIFT DISTRIBUTION")
print("=" * 70)


print(
    uplift_df[
        "Uplift"
    ].describe()
)


positive_uplift_count = (
    uplift_df["Uplift"] > 0
).sum()


negative_uplift_count = (
    uplift_df["Uplift"] < 0
).sum()


zero_uplift_count = (
    uplift_df["Uplift"] == 0
).sum()


print(
    "\nPositive uplift:",
    positive_uplift_count
)

print(
    "Negative uplift:",
    negative_uplift_count
)

print(
    "Zero uplift:",
    zero_uplift_count
)


# ============================================================
# 19. CREATE UPLIFT GROUPS
# ============================================================

def assign_uplift_group(value):

    if value >= 0.10:
        return "High Positive Uplift"

    elif value >= 0.05:
        return "Moderate Positive Uplift"

    elif value > 0:
        return "Low Positive Uplift"

    elif value <= -0.05:
        return "Negative Uplift"

    else:
        return "Near-Zero Uplift"


uplift_df[
    "Uplift_Group"
] = uplift_df[
    "Uplift"
].apply(
    assign_uplift_group
)


print("\nUplift groups:")

print(
    uplift_df[
        "Uplift_Group"
    ]
    .value_counts()
)


# ============================================================
# 20. SAVE INDIVIDUAL UPLIFT PREDICTIONS
# ============================================================

uplift_df.to_csv(
    PREDICTIONS_PATH,
    index=False
)


print(
    "\nSaved:",
    PREDICTIONS_PATH
)


# ============================================================
# 21. OVERALL TREATMENT / CONTROL RATES
# ============================================================

treatment_conversion_rate = (
    Y_test[
        T_test == 1
    ].mean()
)


control_conversion_rate = (
    Y_test[
        T_test == 0
    ].mean()
)


observed_uplift = (
    treatment_conversion_rate
    - control_conversion_rate
)


print("\n" + "=" * 70)
print("OVERALL TREATMENT EFFECT")
print("=" * 70)


print(
    f"\nTreatment conversion rate: "
    f"{treatment_conversion_rate:.6f}"
)

print(
    f"Control conversion rate: "
    f"{control_conversion_rate:.6f}"
)

print(
    f"Observed uplift: "
    f"{observed_uplift:.6f}"
)


# ============================================================
# 22. TOP-K UPLIFT TARGETING
# ============================================================

print("\n" + "=" * 70)
print("TOP-K UPLIFT TARGETING")
print("=" * 70)


sorted_uplift = (
    uplift_df
    .sort_values(
        "Uplift",
        ascending=False
    )
    .reset_index(drop=True)
)


top_k_results = []


for percentage in [
    0.01,
    0.05,
    0.10,
    0.20,
    0.30,
    0.50
]:

    k = max(
        1,
        int(
            len(sorted_uplift)
            * percentage
        )
    )


    top_k = (
        sorted_uplift
        .head(k)
    )


    treatment_rows = (
        top_k[
            top_k["Treatment"] == 1
        ]
    )

    control_rows = (
        top_k[
            top_k["Treatment"] == 0
        ]
    )


    treatment_rate = (
        treatment_rows[
            "Actual_Conversion"
        ].mean()
        if len(treatment_rows) > 0
        else np.nan
    )


    control_rate = (
        control_rows[
            "Actual_Conversion"
        ].mean()
        if len(control_rows) > 0
        else np.nan
    )


    observed_uplift_top_k = (
        treatment_rate
        - control_rate
    )


    average_predicted_uplift = (
        top_k["Uplift"].mean()
    )


    top_k_results.append(
        {
            "Top_K_Percentage":
                percentage * 100,

            "Customers_Selected":
                k,

            "Treatment_Customers":
                len(treatment_rows),

            "Control_Customers":
                len(control_rows),

            "Treatment_Conversion_Rate":
                treatment_rate,

            "Control_Conversion_Rate":
                control_rate,

            "Observed_Uplift":
                observed_uplift_top_k,

            "Average_Predicted_Uplift":
                average_predicted_uplift
        }
    )


top_k_df = pd.DataFrame(
    top_k_results
)


print(
    top_k_df.to_string(
        index=False
    )
)


top_k_df.to_csv(
    TOP_K_PATH,
    index=False
)


print(
    "\nSaved:",
    TOP_K_PATH
)


# ============================================================
# 23. DECILE ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("UPLIFT DECILE ANALYSIS")
print("=" * 70)


sorted_uplift[
    "Decile"
] = pd.qcut(
    sorted_uplift.index,
    q=10,
    labels=False
) + 1


decile_summary = (
    sorted_uplift
    .groupby("Decile")
    .agg(
        Customers=(
            "Uplift",
            "count"
        ),

        Average_Predicted_Uplift=(
            "Uplift",
            "mean"
        ),

        Average_Treatment_Probability=(
            "Treatment_Probability",
            "mean"
        ),

        Average_Control_Probability=(
            "Control_Probability",
            "mean"
        ),

        Actual_Conversion=(
            "Actual_Conversion",
            "mean"
        )
    )
    .reset_index()
)


print(
    decile_summary.to_string(
        index=False
    )
)


decile_summary.to_csv(
    DECILE_PATH,
    index=False
)


print(
    "\nSaved:",
    DECILE_PATH
)


# ============================================================
# 24. QINI-STYLE CURVE
# ============================================================

print("\n" + "=" * 70)
print("CALCULATING QINI-STYLE CURVE")
print("=" * 70)


# Sort customers from highest predicted uplift to lowest.
qini_data = (
    uplift_df
    .sort_values(
        "Uplift",
        ascending=False
    )
    .reset_index(drop=True)
)


qini_rows = []


cumulative_treated = 0
cumulative_control = 0

cumulative_treatment_conversions = 0
cumulative_control_conversions = 0


total_treated = (
    T_test == 1
).sum()


total_control = (
    T_test == 0
).sum()


for i in range(
    len(qini_data)
):

    row = qini_data.iloc[i]


    if row["Treatment"] == 1:

        cumulative_treated += 1

        cumulative_treatment_conversions += (
            row["Actual_Conversion"]
        )

    else:

        cumulative_control += 1

        cumulative_control_conversions += (
            row["Actual_Conversion"]
        )


    if cumulative_treated > 0:

        treatment_rate = (
            cumulative_treatment_conversions
            / cumulative_treated
        )

    else:

        treatment_rate = 0


    if cumulative_control > 0:

        control_rate = (
            cumulative_control_conversions
            / cumulative_control
        )

    else:

        control_rate = 0


    # Estimate incremental conversions among
    # the selected population using the
    # treatment/control rate difference.

    incremental_effect = (
        treatment_rate
        - control_rate
    )


    qini_rows.append(
        {
            "Population": i + 1,

            "Population_Percentage":
                (i + 1)
                / len(qini_data)
                * 100,

            "Cumulative_Treated":
                cumulative_treated,

            "Cumulative_Control":
                cumulative_control,

            "Treatment_Rate":
                treatment_rate,

            "Control_Rate":
                control_rate,

            "Incremental_Effect":
                incremental_effect
        }
    )


qini_df = pd.DataFrame(
    qini_rows
)


qini_df.to_csv(
    QINI_PATH,
    index=False
)


print(
    "Saved:",
    QINI_PATH
)


# ============================================================
# 25. SUMMARY METRICS
# ============================================================

summary_df = pd.DataFrame(
    [
        {
            "Metric":
                "Treatment_Model_ROC_AUC",

            "Value":
                treatment_auc
        },

        {
            "Metric":
                "Control_Model_ROC_AUC",

            "Value":
                control_auc
        },

        {
            "Metric":
                "Treatment_Conversion_Rate",

            "Value":
                treatment_conversion_rate
        },

        {
            "Metric":
                "Control_Conversion_Rate",

            "Value":
                control_conversion_rate
        },

        {
            "Metric":
                "Observed_Uplift",

            "Value":
                observed_uplift
        },

        {
            "Metric":
                "Positive_Uplift_Count",

            "Value":
                positive_uplift_count
        },

        {
            "Metric":
                "Negative_Uplift_Count",

            "Value":
                negative_uplift_count
        },

        {
            "Metric":
                "Zero_Uplift_Count",

            "Value":
                zero_uplift_count
        },

        {
            "Metric":
                "Average_Predicted_Uplift",

            "Value":
                uplift.mean()
        },

        {
            "Metric":
                "Maximum_Predicted_Uplift",

            "Value":
                uplift.max()
        },

        {
            "Metric":
                "Minimum_Predicted_Uplift",

            "Value":
                uplift.min()
        }
    ]
)


summary_df.to_csv(
    SUMMARY_PATH,
    index=False
)


print(
    "\nSaved:",
    SUMMARY_PATH
)


# ============================================================
# 26. MODEL RESULTS
# ============================================================

model_results_df = pd.DataFrame(
    [
        {
            "Model":
                "Treatment Model",

            "ROC_AUC":
                treatment_auc,

            "Training_Samples":
                len(X_treatment),

            "Positive_Outcomes":
                int(Y_treatment.sum())
        },

        {
            "Model":
                "Control Model",

            "ROC_AUC":
                control_auc,

            "Training_Samples":
                len(X_control),

            "Positive_Outcomes":
                int(Y_control.sum())
        }
    ]
)


model_results_df.to_csv(
    MODEL_RESULTS_PATH,
    index=False
)


print(
    "Saved:",
    MODEL_RESULTS_PATH
)


# ============================================================
# 27. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("PHASE 6 - TWO-MODEL UPLIFT COMPLETED")
print("=" * 70)


print(
    "\nTreatment model ROC-AUC:",
    f"{treatment_auc:.4f}"
)

print(
    "Control model ROC-AUC:",
    f"{control_auc:.4f}"
)

print(
    "\nTreatment conversion rate:",
    f"{treatment_conversion_rate:.6f}"
)

print(
    "Control conversion rate:",
    f"{control_conversion_rate:.6f}"
)

print(
    "Observed uplift:",
    f"{observed_uplift:.6f}"
)

print(
    "\nPositive predicted uplift:",
    positive_uplift_count
)

print(
    "Negative predicted uplift:",
    negative_uplift_count
)


print("\nFiles created:")

print(
    f"1. {PREDICTIONS_PATH}"
)

print(
    f"2. {SUMMARY_PATH}"
)

print(
    f"3. {TOP_K_PATH}"
)

print(
    f"4. {DECILE_PATH}"
)

print(
    f"5. {QINI_PATH}"
)

print(
    f"6. {MODEL_RESULTS_PATH}"
)


print("\n" + "=" * 70)
print("IMPORTANT METHODOLOGICAL NOTE")
print("=" * 70)

print(
    "\nThese uplift scores are derived from the Criteo "
    "treatment/control experiment."
)

print(
    "They must NOT be directly assigned to the "
    "banking customers because the banking dataset "
    "does not contain randomized treatment/control outcomes."
)

print(
    "\nThe Criteo experiment demonstrates the "
    "treatment-response component of the proposed framework."
)

print(
    "\nPhase 6 is complete."
)