# ============================================================
# PHASE 4 - HISTOGRAM GRADIENT BOOSTING CLASSIFIER
# Customer Retention Analytics
# ============================================================

import os
import warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)
from sklearn.inspection import permutation_importance
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

FEATURES_PATH = "results/customer_features.csv"
RISK_TARGET_PATH = "results/customer_retention_risk_scores.csv"
SEGMENTS_PATH = "results/customer_segments.csv"

MODEL_RESULTS_PATH = "results/hgb_retention_model_results.csv"
PREDICTIONS_PATH = "results/hgb_retention_predictions.csv"
IMPORTANCE_PATH = "results/hgb_retention_feature_importance.csv"
COMPARISON_PATH = "results/retention_model_comparison_with_hgb.csv"

RANDOM_STATE = 42


# ============================================================
# CREATE RESULTS DIRECTORY
# ============================================================

os.makedirs("results", exist_ok=True)


print("=" * 70)
print("PHASE 4 - HISTOGRAM GRADIENT BOOSTING CLASSIFIER")
print("=" * 70)


# ============================================================
# 1. LOAD CUSTOMER FEATURES
# ============================================================

print("\nLoading customer features...")

features_df = pd.read_csv(FEATURES_PATH)

print(
    "Customer features shape:",
    features_df.shape
)


# ============================================================
# 2. LOAD RETENTION TARGET
# ============================================================

print("\nLoading retention-risk target...")

risk_df = pd.read_csv(RISK_TARGET_PATH)

print(
    "Risk target shape:",
    risk_df.shape
)

print("\nRisk target columns:")
print(risk_df.columns.tolist())


if "Customer_ID" not in risk_df.columns:
    raise ValueError(
        "Customer_ID not found in retention target file."
    )

if "Retention_Risk" not in risk_df.columns:
    raise ValueError(
        "Retention_Risk not found in retention target file."
    )


# ============================================================
# 3. LOAD CUSTOMER SEGMENTS
# ============================================================

print("\nLoading K-Prototypes customer segments...")

segments_df = pd.read_csv(SEGMENTS_PATH)

print(
    "Customer segments shape:",
    segments_df.shape
)

if "Customer_ID" not in segments_df.columns:
    raise ValueError(
        "Customer_ID not found in customer segments file."
    )

if "Cluster" not in segments_df.columns:
    raise ValueError(
        "Cluster not found in customer segments file."
    )


# ============================================================
# 4. MERGE DATASETS
# ============================================================

print("\nMerging datasets...")


# First merge customer features with retention target.
df = features_df.merge(
    risk_df[
        [
            "Customer_ID",
            "Retention_Risk"
        ]
    ],
    on="Customer_ID",
    how="inner"
)


# Add K-Prototypes cluster.
df = df.merge(
    segments_df[
        [
            "Customer_ID",
            "Cluster"
        ]
    ],
    on="Customer_ID",
    how="left"
)


print(
    "Merged dataset shape:",
    df.shape
)


# ============================================================
# 5. CHECK TARGET
# ============================================================

print("\nTarget distribution:")

print(
    df["Retention_Risk"]
    .value_counts()
    .sort_index()
)


print("\nTarget percentage:")

print(
    (
        df["Retention_Risk"]
        .value_counts(normalize=True)
        .sort_index()
        * 100
    )
)


# ============================================================
# 6. DEFINE FEATURES
# ============================================================

print("\nPreparing predictor features...")


# ------------------------------------------------------------
# Important:
#
# We deliberately exclude future information.
#
# This prevents data leakage.
# ------------------------------------------------------------

excluded_columns = [
    "Customer_ID",

    # Target
    "Retention_Risk",

    # Future information
    "future_transactions",
    "future_spend",
    "future_logins",
    "future_complaints",
    "future_average_balance",
    "future_monthly_transactions",
    "future_monthly_spend",

    # These are calculated using future information
    "Transaction_Change_Rate",
    "Spend_Change_Rate"
]


# Date columns are also excluded.
excluded_columns += [
    "Last_Transaction_Date",
    "First_Activity_Date"
]


# Create candidate feature list.
candidate_features = [
    column
    for column in df.columns
    if column not in excluded_columns
]


print(
    "\nCandidate predictor features:",
    len(candidate_features)
)


# ------------------------------------------------------------
# Account_Type is categorical.
# ------------------------------------------------------------

if "Account_Type" in candidate_features:

    categorical_features = [
        "Account_Type"
    ]

else:

    categorical_features = []


# Cluster is the K-Prototypes segmentation result.
#
# We include it as a categorical customer-segment feature.
if "Cluster" in candidate_features:

    categorical_features.append(
        "Cluster"
    )


numerical_features = [
    column
    for column in candidate_features
    if column not in categorical_features
]


print("\nCategorical features:")
print(categorical_features)

print("\nNumerical features:")
print(numerical_features)


# ============================================================
# 7. CHECK FOR MISSING FEATURES
# ============================================================

missing_features = [
    column
    for column in candidate_features
    if column not in df.columns
]

if missing_features:

    raise ValueError(
        "Missing predictor columns:\n"
        + str(missing_features)
    )


# ============================================================
# 8. PREPARE X AND y
# ============================================================

X = df[candidate_features].copy()

y = df["Retention_Risk"].astype(int)


# Handle numerical missing values.
for column in numerical_features:

    if X[column].isnull().any():

        X[column] = X[column].fillna(
            X[column].median()
        )


# Handle categorical missing values.
for column in categorical_features:

    if X[column].isnull().any():

        X[column] = X[column].fillna(
            X[column].mode()[0]
        )

    X[column] = X[column].astype(str)


# ============================================================
# 9. TRAIN / TEST SPLIT
# ============================================================

print("\nSplitting data into training and testing sets...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)


print(
    "Training customers:",
    len(X_train)
)

print(
    "Testing customers:",
    len(X_test)
)


# ============================================================
# 10. ENCODE CATEGORICAL FEATURES
# ============================================================

print("\nEncoding categorical variables...")


# HistGradientBoostingClassifier works with numerical input.
#
# We use one-hot encoding for Account_Type and Cluster.

if categorical_features:

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                categorical_features
            )
        ],
        remainder="passthrough"
    )

else:

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                "passthrough",
                numerical_features
            )
        ],
        remainder="drop"
    )


X_train_processed = preprocessor.fit_transform(
    X_train
)

X_test_processed = preprocessor.transform(
    X_test
)


# ============================================================
# 11. GET PROCESSED FEATURE NAMES
# ============================================================

feature_names = (
    preprocessor
    .get_feature_names_out()
)


print(
    "\nNumber of processed features:",
    len(feature_names)
)


# Convert to DataFrame for readability.
X_train_processed = pd.DataFrame(
    X_train_processed,
    columns=feature_names,
    index=X_train.index
)

X_test_processed = pd.DataFrame(
    X_test_processed,
    columns=feature_names,
    index=X_test.index
)


# ============================================================
# 12. HANDLE CLASS IMBALANCE
# ============================================================

print("\nCalculating balanced sample weights...")

sample_weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train
)


print(
    "Positive training samples:",
    int(y_train.sum())
)

print(
    "Negative training samples:",
    int((y_train == 0).sum())
)


# ============================================================
# 13. CREATE HISTOGRAM GRADIENT BOOSTING CLASSIFIER
# ============================================================

print("\n" + "=" * 70)
print("TRAINING HISTOGRAM GRADIENT BOOSTING CLASSIFIER")
print("=" * 70)


hgb_model = HistGradientBoostingClassifier(
    learning_rate=0.05,
    max_iter=300,
    max_leaf_nodes=31,
    min_samples_leaf=20,
    l2_regularization=1.0,
    early_stopping=True,
    random_state=RANDOM_STATE
)


# ============================================================
# 14. TRAIN MODEL
# ============================================================

hgb_model.fit(
    X_train_processed,
    y_train,
    sample_weight=sample_weights
)


print("\nHGB Classifier training completed.")


# ============================================================
# 15. MAKE PREDICTIONS
# ============================================================

y_pred = hgb_model.predict(
    X_test_processed
)

y_probability = hgb_model.predict_proba(
    X_test_processed
)[:, 1]


# ============================================================
# 16. CALCULATE EVALUATION METRICS
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    y_probability
)

pr_auc = average_precision_score(
    y_test,
    y_probability
)


# ============================================================
# 17. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 70)
print("HISTOGRAM GRADIENT BOOSTING RESULTS")
print("=" * 70)

print(
    f"\nAccuracy : {accuracy:.4f}"
)

print(
    f"Precision: {precision:.4f}"
)

print(
    f"Recall   : {recall:.4f}"
)

print(
    f"F1 Score : {f1:.4f}"
)

print(
    f"ROC-AUC  : {roc_auc:.4f}"
)

print(
    f"PR-AUC   : {pr_auc:.4f}"
)


# ============================================================
# 18. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred
)


print("\nConfusion Matrix:")

print(cm)


# ============================================================
# 19. CLASSIFICATION REPORT
# ============================================================

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# ============================================================
# 20. SAVE MODEL RESULTS
# ============================================================

model_results = pd.DataFrame(
    [
        {
            "Model": "Histogram Gradient Boosting Classifier",
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "ROC_AUC": roc_auc,
            "PR_AUC": pr_auc
        }
    ]
)


model_results.to_csv(
    MODEL_RESULTS_PATH,
    index=False
)


print(
    "\nSaved:",
    MODEL_RESULTS_PATH
)


# ============================================================
# 21. SAVE TEST PREDICTIONS
# ============================================================

prediction_df = pd.DataFrame(
    {
        "Customer_ID": df.loc[
            X_test.index,
            "Customer_ID"
        ],

        "Actual_Retention_Risk": y_test,

        "Predicted_Retention_Risk": y_pred,

        "HGB_Risk_Probability": y_probability
    }
)


# Add customer segment if available.
if "Cluster" in df.columns:

    prediction_df["Cluster"] = df.loc[
        X_test.index,
        "Cluster"
    ].values


prediction_df.to_csv(
    PREDICTIONS_PATH,
    index=False
)


print(
    "Saved:",
    PREDICTIONS_PATH
)


# ============================================================
# 22. PERMUTATION FEATURE IMPORTANCE
# ============================================================

print("\nCalculating permutation feature importance...")

print(
    "This may take some time..."
)


permutation_result = permutation_importance(
    hgb_model,
    X_test_processed,
    y_test,
    scoring="roc_auc",
    n_repeats=5,
    random_state=RANDOM_STATE,
    n_jobs=-1
)


importance_df = pd.DataFrame(
    {
        "Feature": feature_names,

        "Importance_Mean":
            permutation_result.importances_mean,

        "Importance_Std":
            permutation_result.importances_std
    }
)


importance_df = (
    importance_df
    .sort_values(
        "Importance_Mean",
        ascending=False
    )
    .reset_index(drop=True)
)


importance_df.to_csv(
    IMPORTANCE_PATH,
    index=False
)


print(
    "\nSaved:",
    IMPORTANCE_PATH
)


# ============================================================
# 23. DISPLAY TOP FEATURES
# ============================================================

print("\n" + "=" * 70)
print("TOP HGB FEATURES")
print("=" * 70)

print(
    importance_df.head(15)
    .to_string(index=False)
)


# ============================================================
# 24. COMPARE WITH PREVIOUS MODELS
# ============================================================

print("\n" + "=" * 70)
print("COMPARING HGB WITH PREVIOUS RETENTION MODELS")
print("=" * 70)


OLD_RESULTS_PATH = (
    "results/retention_model_comparison.csv"
)


if os.path.exists(OLD_RESULTS_PATH):

    old_results = pd.read_csv(
        OLD_RESULTS_PATH
    )

    # Make sure the columns match.
    comparison_df = pd.concat(
        [
            old_results,
            model_results
        ],
        ignore_index=True
    )

    comparison_df.to_csv(
        COMPARISON_PATH,
        index=False
    )

    print("\nPrevious models:")
    print(
        old_results.to_string(
            index=False
        )
    )

    print("\nUpdated comparison:")
    print(
        comparison_df.to_string(
            index=False
        )
    )

    print(
        "\nSaved:",
        COMPARISON_PATH
    )

else:

    print(
        "\nPrevious model comparison file was not found."
    )

    model_results.to_csv(
        COMPARISON_PATH,
        index=False
    )

    print(
        "Created new comparison file:",
        COMPARISON_PATH
    )


# ============================================================
# 25. CREATE FULL CUSTOMER RISK SCORES
# ============================================================

print("\n" + "=" * 70)
print("GENERATING CUSTOMER-LEVEL HGB RISK SCORES")
print("=" * 70)


# Predict risk for ALL customers.
all_X_processed = preprocessor.transform(X)

all_X_processed = pd.DataFrame(
    all_X_processed,
    columns=feature_names,
    index=X.index
)


all_risk_probability = (
    hgb_model
    .predict_proba(all_X_processed)[:, 1]
)


all_risk_prediction = (
    all_risk_probability >= 0.5
).astype(int)


customer_risk_scores = pd.DataFrame(
    {
        "Customer_ID": df["Customer_ID"],

        "Retention_Risk": df[
            "Retention_Risk"
        ],

        "HGB_Risk_Prediction":
            all_risk_prediction,

        "HGB_Risk_Probability":
            all_risk_probability
    }
)


# Add K-Prototypes segment.
if "Cluster" in df.columns:

    customer_risk_scores[
        "Cluster"
    ] = df["Cluster"].values


# Add Account Type.
if "Account_Type" in df.columns:

    customer_risk_scores[
        "Account_Type"
    ] = df["Account_Type"].values


customer_risk_scores.to_csv(
    "results/hgb_customer_risk_scores.csv",
    index=False
)


print(
    "\nSaved:",
    "results/hgb_customer_risk_scores.csv"
)


# ============================================================
# 26. RISK DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("HGB CUSTOMER RISK DISTRIBUTION")
print("=" * 70)


print(
    customer_risk_scores[
        "HGB_Risk_Probability"
    ].describe()
)


# ============================================================
# 27. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("PHASE 4 COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nModel:")
print(
    "Histogram Gradient Boosting Classifier"
)

print(
    f"\nROC-AUC: {roc_auc:.4f}"
)

print(
    f"PR-AUC : {pr_auc:.4f}"
)

print(
    f"Accuracy: {accuracy:.4f}"
)

print(
    f"Precision: {precision:.4f}"
)

print(
    f"Recall: {recall:.4f}"
)

print(
    f"F1 Score: {f1:.4f}"
)

print("\nFiles created/updated:")

print(
    "1. results/hgb_retention_model_results.csv"
)

print(
    "2. results/hgb_retention_predictions.csv"
)

print(
    "3. results/hgb_retention_feature_importance.csv"
)

print(
    "4. results/retention_model_comparison_with_hgb.csv"
)

print(
    "5. results/hgb_customer_risk_scores.csv"
)

print("\nPhase 4 is ready for the next stage.")