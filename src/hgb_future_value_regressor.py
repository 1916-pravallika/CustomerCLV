# ============================================================
# PHASE 5 - HISTOGRAM GRADIENT BOOSTING REGRESSOR
# Customer Retention Analytics
# ============================================================

import os
import warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

FEATURES_PATH = "results/customer_features.csv"
SEGMENTS_PATH = "results/customer_segments.csv"

MODEL_RESULTS_PATH = (
    "results/hgb_future_value_model_results.csv"
)

PREDICTIONS_PATH = (
    "results/hgb_future_value_predictions.csv"
)

IMPORTANCE_PATH = (
    "results/hgb_future_value_feature_importance.csv"
)

CUSTOMER_VALUE_PATH = (
    "results/hgb_customer_future_value.csv"
)

RANDOM_STATE = 42


# ============================================================
# CREATE RESULTS DIRECTORY
# ============================================================

os.makedirs("results", exist_ok=True)


print("=" * 70)
print("PHASE 5 - HISTOGRAM GRADIENT BOOSTING REGRESSOR")
print("=" * 70)


# ============================================================
# 1. LOAD CUSTOMER FEATURES
# ============================================================

print("\nLoading customer features...")

df = pd.read_csv(
    FEATURES_PATH
)

print(
    "Customer features shape:",
    df.shape
)


# ============================================================
# 2. LOAD K-PROTOTYPES SEGMENTS
# ============================================================

print("\nLoading K-Prototypes customer segments...")

segments_df = pd.read_csv(
    SEGMENTS_PATH
)

print(
    "Customer segments shape:",
    segments_df.shape
)


if "Customer_ID" not in segments_df.columns:
    raise ValueError(
        "Customer_ID not found in customer segments."
    )

if "Cluster" not in segments_df.columns:
    raise ValueError(
        "Cluster not found in customer segments."
    )


# ============================================================
# 3. MERGE CUSTOMER SEGMENTS
# ============================================================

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
    "\nMerged dataset shape:",
    df.shape
)


# ============================================================
# 4. CHECK TARGET
# ============================================================

TARGET = "future_spend"

if TARGET not in df.columns:
    raise ValueError(
        "future_spend was not found in customer features."
    )


print("\nFuture-spend target statistics:")

print(
    df[TARGET].describe()
)


# ============================================================
# 5. DEFINE PREDICTOR FEATURES
# ============================================================

print("\nPreparing predictor features...")


# ------------------------------------------------------------
# Future-derived variables are excluded to prevent leakage.
# ------------------------------------------------------------

excluded_columns = [

    # Identifier
    "Customer_ID",

    # Target
    "future_spend",

    # Future information
    "future_transactions",
    "future_logins",
    "future_complaints",
    "future_average_balance",

    "future_monthly_transactions",
    "future_monthly_spend",

    # Future-derived change features
    "Transaction_Change_Rate",
    "Spend_Change_Rate",

    # Date fields
    "Last_Transaction_Date",
    "First_Activity_Date"
]


candidate_features = [
    column
    for column in df.columns
    if column not in excluded_columns
]


print(
    "\nNumber of candidate features:",
    len(candidate_features)
)


# ============================================================
# 6. IDENTIFY CATEGORICAL FEATURES
# ============================================================

categorical_features = []

if "Account_Type" in candidate_features:

    categorical_features.append(
        "Account_Type"
    )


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

X = df[
    candidate_features
].copy()

y = df[
    TARGET
].copy()


# ============================================================
# 9. HANDLE MISSING VALUES
# ============================================================

print("\nChecking missing values...")


for column in numerical_features:

    if X[column].isnull().any():

        X[column] = X[column].fillna(
            X[column].median()
        )


for column in categorical_features:

    if X[column].isnull().any():

        X[column] = X[column].fillna(
            X[column].mode()[0]
        )

    X[column] = X[column].astype(str)


print(
    "Missing values handled."
)


# ============================================================
# 10. TRAIN / TEST SPLIT
# ============================================================

print("\nSplitting data...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE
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
# 11. ENCODE CATEGORICAL FEATURES
# ============================================================

print("\nEncoding categorical features...")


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


X_train_processed = (
    preprocessor.fit_transform(
        X_train
    )
)

X_test_processed = (
    preprocessor.transform(
        X_test
    )
)


# ============================================================
# 12. FEATURE NAMES
# ============================================================

feature_names = (
    preprocessor
    .get_feature_names_out()
)


print(
    "\nNumber of processed features:",
    len(feature_names)
)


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
# 13. TRAIN HGB REGRESSOR
# ============================================================

print("\n" + "=" * 70)
print("TRAINING HISTOGRAM GRADIENT BOOSTING REGRESSOR")
print("=" * 70)


hgb_model = HistGradientBoostingRegressor(
    learning_rate=0.05,
    max_iter=300,
    max_leaf_nodes=31,
    min_samples_leaf=20,
    l2_regularization=1.0,
    early_stopping=True,
    random_state=RANDOM_STATE
)


hgb_model.fit(
    X_train_processed,
    y_train
)


print(
    "\nHGB Regressor training completed."
)


# ============================================================
# 14. PREDICT FUTURE VALUE
# ============================================================

y_pred = hgb_model.predict(
    X_test_processed
)


# Prevent negative predicted spending.
y_pred = np.maximum(
    y_pred,
    0
)


# ============================================================
# 15. CALCULATE REGRESSION METRICS
# ============================================================

mae = mean_absolute_error(
    y_test,
    y_pred
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        y_pred
    )
)

r2 = r2_score(
    y_test,
    y_pred
)


# ============================================================
# 16. BASELINE MODEL
# ============================================================

# Baseline prediction = mean training future spend.

baseline_prediction = np.full(
    len(y_test),
    y_train.mean()
)


baseline_mae = mean_absolute_error(
    y_test,
    baseline_prediction
)

baseline_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        baseline_prediction
    )
)

baseline_r2 = r2_score(
    y_test,
    baseline_prediction
)


# ============================================================
# 17. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 70)
print("HISTOGRAM GRADIENT BOOSTING REGRESSOR RESULTS")
print("=" * 70)

print(
    f"\nMAE : {mae:,.2f}"
)

print(
    f"RMSE: {rmse:,.2f}"
)

print(
    f"R²  : {r2:.4f}"
)


print("\nBaseline results:")

print(
    f"Baseline MAE : {baseline_mae:,.2f}"
)

print(
    f"Baseline RMSE: {baseline_rmse:,.2f}"
)

print(
    f"Baseline R²  : {baseline_r2:.4f}"
)


# ============================================================
# 18. SAVE MODEL RESULTS
# ============================================================

model_results = pd.DataFrame(
    [
        {
            "Model":
                "Histogram Gradient Boosting Regressor",

            "MAE":
                mae,

            "RMSE":
                rmse,

            "R2":
                r2
        },
        {
            "Model":
                "Mean Baseline",

            "MAE":
                baseline_mae,

            "RMSE":
                baseline_rmse,

            "R2":
                baseline_r2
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
# 19. SAVE TEST PREDICTIONS
# ============================================================

prediction_df = pd.DataFrame(
    {
        "Customer_ID":
            df.loc[
                X_test.index,
                "Customer_ID"
            ].values,

        "Actual_Future_Spend":
            y_test.values,

        "Predicted_Future_Value":
            y_pred
    }
)


# Add cluster
if "Cluster" in df.columns:

    prediction_df["Cluster"] = (
        df.loc[
            X_test.index,
            "Cluster"
        ].values
    )


# Add account type
if "Account_Type" in df.columns:

    prediction_df["Account_Type"] = (
        df.loc[
            X_test.index,
            "Account_Type"
        ].values
    )


prediction_df.to_csv(
    PREDICTIONS_PATH,
    index=False
)


print(
    "Saved:",
    PREDICTIONS_PATH
)


# ============================================================
# 20. PERMUTATION FEATURE IMPORTANCE
# ============================================================

print("\nCalculating permutation feature importance...")

print(
    "This may take some time..."
)


permutation_result = permutation_importance(
    hgb_model,
    X_test_processed,
    y_test,
    scoring="neg_root_mean_squared_error",
    n_repeats=5,
    random_state=RANDOM_STATE,
    n_jobs=-1
)


importance_df = pd.DataFrame(
    {
        "Feature":
            feature_names,

        "Importance_Mean":
            permutation_result
            .importances_mean,

        "Importance_Std":
            permutation_result
            .importances_std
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
# 21. DISPLAY TOP FEATURES
# ============================================================

print("\n" + "=" * 70)
print("TOP HGB REGRESSOR FEATURES")
print("=" * 70)

print(
    importance_df
    .head(15)
    .to_string(index=False)
)


# ============================================================
# 22. PREDICT FUTURE VALUE FOR ALL CUSTOMERS
# ============================================================

print("\n" + "=" * 70)
print("GENERATING CUSTOMER-LEVEL FUTURE VALUE SCORES")
print("=" * 70)


all_X_processed = (
    preprocessor.transform(X)
)


all_X_processed = pd.DataFrame(
    all_X_processed,
    columns=feature_names,
    index=X.index
)


all_future_value = (
    hgb_model.predict(
        all_X_processed
    )
)


# Prevent negative values.
all_future_value = np.maximum(
    all_future_value,
    0
)


# ============================================================
# 23. CREATE CUSTOMER VALUE OUTPUT
# ============================================================

customer_value_df = pd.DataFrame(
    {
        "Customer_ID":
            df["Customer_ID"].values,

        "Actual_Future_Spend":
            df["future_spend"].values,

        "Predicted_Future_Value":
            all_future_value
    }
)


# Add cluster
if "Cluster" in df.columns:

    customer_value_df[
        "Cluster"
    ] = df["Cluster"].values


# Add account type
if "Account_Type" in df.columns:

    customer_value_df[
        "Account_Type"
    ] = df["Account_Type"].values


# ============================================================
# 24. CREATE RELATIVE VALUE PERCENTILE
# ============================================================

customer_value_df[
    "Future_Value_Percentile"
] = (
    customer_value_df[
        "Predicted_Future_Value"
    ]
    .rank(
        pct=True
    )
    * 100
)


# ============================================================
# 25. CREATE VALUE SEGMENTS
# ============================================================

customer_value_df[
    "Future_Value_Segment"
] = pd.cut(
    customer_value_df[
        "Future_Value_Percentile"
    ],
    bins=[
        0,
        33.33,
        66.67,
        100
    ],
    labels=[
        "Low",
        "Medium",
        "High",
        # Note: 3 bins => 3 labels
    ],
    include_lowest=True
)


# ============================================================
# 26. SAVE CUSTOMER VALUE
# ============================================================

customer_value_df.to_csv(
    CUSTOMER_VALUE_PATH,
    index=False
)


print(
    "\nSaved:",
    CUSTOMER_VALUE_PATH
)


# ============================================================
# 27. VALUE DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("PREDICTED FUTURE VALUE DISTRIBUTION")
print("=" * 70)

print(
    customer_value_df[
        "Predicted_Future_Value"
    ].describe()
)


print("\nFuture Value Segment distribution:")

print(
    customer_value_df[
        "Future_Value_Segment"
    ].value_counts(
        dropna=False
    )
)


# ============================================================
# 28. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("PHASE 5 COMPLETED")
print("=" * 70)

print(
    "\nModel:"
)

print(
    "Histogram Gradient Boosting Regressor"
)

print(
    f"\nMAE : {mae:,.2f}"
)

print(
    f"RMSE: {rmse:,.2f}"
)

print(
    f"R²  : {r2:.4f}"
)

print("\nFiles created:")

print(
    f"1. {MODEL_RESULTS_PATH}"
)

print(
    f"2. {PREDICTIONS_PATH}"
)

print(
    f"3. {IMPORTANCE_PATH}"
)

print(
    f"4. {CUSTOMER_VALUE_PATH}"
)

print(
    "\nPhase 5 is ready for the next stage."
)