import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from xgboost import XGBClassifier


# ============================================================
# XGBOOST RETENTION RISK MODEL
# ============================================================

print("=" * 70)
print("XGBOOST RETENTION RISK MODEL")
print("=" * 70)


# ============================================================
# 1. LOAD DATA
# ============================================================

print("\nLoading customer features...")

features = pd.read_csv(
    "results/customer_features.csv"
)

risk_scores = pd.read_csv(
    "results/customer_retention_risk_scores.csv"
)

print(
    "Customer features shape:",
    features.shape
)

print(
    "Risk target shape:",
    risk_scores.shape
)


# ============================================================
# 2. MERGE RETENTION TARGET
# ============================================================

target_columns = [
    "Customer_ID",
    "Retention_Risk"
]

target_df = risk_scores[
    target_columns
].copy()


df = features.merge(
    target_df,
    on="Customer_ID",
    how="inner"
)


print(
    "\nMerged dataset shape:",
    df.shape
)


# ============================================================
# 3. DEFINE TARGET
# ============================================================

target = "Retention_Risk"


# ============================================================
# 4. REMOVE FUTURE / TARGET / IDENTIFIER COLUMNS
# ============================================================

exclude_columns = [

    # Target
    "Retention_Risk",

    # Customer identifier
    "Customer_ID",

    # Future information
    "future_transactions",
    "future_spend",
    "future_logins",
    "future_complaints",
    "future_average_balance",

    # Future-derived changes
    "Transaction_Change_Rate",
    "Spend_Change_Rate",

]


# Remove columns that actually exist
exclude_columns = [
    col
    for col in exclude_columns
    if col in df.columns
]


feature_columns = [
    col
    for col in df.columns
    if col not in exclude_columns
]


X = df[
    feature_columns
].copy()

y = df[
    target
].copy()


print(
    "\nNumber of predictor features:",
    len(feature_columns)
)

print(
    "Number of customers:",
    len(df)
)

print(
    "\nTarget distribution:"
)

print(
    y.value_counts()
)

print(
    "\nTarget percentage:"
)

print(
    y.value_counts(normalize=True) * 100
)


# ============================================================
# 5. CHECK FOR NON-NUMERIC FEATURES
# ============================================================

non_numeric = X.select_dtypes(
    exclude=np.number
).columns.tolist()


if len(non_numeric) > 0:

    print(
        "\nNon-numeric columns found:"
    )

    print(
        non_numeric
    )

    raise ValueError(
        "XGBoost input contains non-numeric columns. "
        "Please encode them before training."
    )


# ============================================================
# 6. HANDLE MISSING VALUES
# ============================================================

missing_count = X.isna().sum().sum()

print(
    "\nMissing feature values:",
    missing_count
)


if missing_count > 0:

    X = X.fillna(
        X.median(numeric_only=True)
    )


# ============================================================
# 7. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42,

    stratify=y
)


print(
    "\nTraining samples:",
    len(X_train)
)

print(
    "Testing samples:",
    len(X_test)
)


# ============================================================
# 8. HANDLE CLASS IMBALANCE
# ============================================================

positive_count = (
    y_train == 1
).sum()

negative_count = (
    y_train == 0
).sum()


scale_pos_weight = (
    negative_count /
    positive_count
)


print(
    "\nPositive training samples:",
    positive_count
)

print(
    "Negative training samples:",
    negative_count
)

print(
    "scale_pos_weight:",
    scale_pos_weight
)


# ============================================================
# 9. CREATE XGBOOST MODEL
# ============================================================

model = XGBClassifier(

    n_estimators=400,

    learning_rate=0.05,

    max_depth=5,

    min_child_weight=5,

    subsample=0.80,

    colsample_bytree=0.80,

    reg_lambda=1.0,

    objective="binary:logistic",

    eval_metric="logloss",

    scale_pos_weight=scale_pos_weight,

    random_state=42,

    n_jobs=-1
)


# ============================================================
# 10. TRAIN MODEL
# ============================================================

print(
    "\nTraining XGBoost..."
)

model.fit(
    X_train,
    y_train
)


print(
    "XGBoost training completed."
)


# ============================================================
# 11. PREDICTIONS
# ============================================================

y_probability = model.predict_proba(
    X_test
)[:, 1]


y_prediction = (
    y_probability >= 0.50
).astype(int)


# ============================================================
# 12. EVALUATION
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_prediction
)

precision = precision_score(
    y_test,
    y_prediction,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_prediction,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_prediction,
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
# 13. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_prediction
)


print(
    "\n"
    + "=" * 70
)

print(
    "XGBOOST RESULTS"
)

print(
    "=" * 70
)

print(
    f"Accuracy  : {accuracy:.4f}"
)

print(
    f"Precision : {precision:.4f}"
)

print(
    f"Recall    : {recall:.4f}"
)

print(
    f"F1 Score  : {f1:.4f}"
)

print(
    f"ROC-AUC   : {roc_auc:.4f}"
)

print(
    f"PR-AUC    : {pr_auc:.4f}"
)

print(
    "\nConfusion Matrix:"
)

print(
    cm
)


# ============================================================
# 14. FEATURE IMPORTANCE
# ============================================================

importance_df = pd.DataFrame({

    "Feature":
        feature_columns,

    "Importance":
        model.feature_importances_

})


importance_df = (
    importance_df
    .sort_values(
        "Importance",
        ascending=False
    )
    .reset_index(drop=True)
)


print(
    "\nTop 15 XGBoost features:"
)

print(
    importance_df.head(15).to_string(
        index=False
    )
)


# ============================================================
# 15. SAVE MODEL RESULTS
# ============================================================

model_result = pd.DataFrame({

    "Model": [
        "XGBoost"
    ],

    "Accuracy": [
        accuracy
    ],

    "Precision": [
        precision
    ],

    "Recall": [
        recall
    ],

    "F1": [
        f1
    ],

    "ROC_AUC": [
        roc_auc
    ],

    "PR_AUC": [
        pr_auc
    ]
})


model_result.to_csv(
    "results/xgboost_retention_model_results.csv",
    index=False
)


# ============================================================
# 16. SAVE FEATURE IMPORTANCE
# ============================================================

importance_df.to_csv(

    "results/xgboost_retention_feature_importance.csv",

    index=False
)


# ============================================================
# 17. SAVE TEST PREDICTIONS
# ============================================================

prediction_df = pd.DataFrame({

    "Customer_ID":
        df.loc[
            X_test.index,
            "Customer_ID"
        ].values,

    "Actual_Retention_Risk":
        y_test.values,

    "XGBoost_Risk_Probability":
        y_probability,

    "XGBoost_Risk_Prediction":
        y_prediction
})


prediction_df.to_csv(

    "results/xgboost_retention_predictions.csv",

    index=False
)


# ============================================================
# 18. CREATE MODEL COMPARISON
# ============================================================

existing_results = pd.read_csv(

    "results/retention_model_comparison.csv"

)


comparison = pd.concat(

    [
        existing_results,
        model_result
    ],

    ignore_index=True

)


comparison.to_csv(

    "results/retention_model_comparison_with_xgboost.csv",

    index=False
)


# ============================================================
# 19. PRINT FINAL COMPARISON
# ============================================================

print(
    "\n"
    + "=" * 70
)

print(
    "ALL RETENTION MODELS"
)

print(
    "=" * 70
)

print(
    comparison.to_string(
        index=False
    )
)


# ============================================================
# 20. FIND BEST ROC-AUC
# ============================================================

best_roc_model = comparison.loc[
    comparison["ROC_AUC"].idxmax()
]


print(
    "\nHighest ROC-AUC model:"
)

print(
    best_roc_model.to_string()
)


# ============================================================
# 21. FIND BEST PR-AUC
# ============================================================

best_pr_model = comparison.loc[
    comparison["PR_AUC"].idxmax()
]


print(
    "\nHighest PR-AUC model:"
)

print(
    best_pr_model.to_string()
)


# ============================================================
# 22. COMPLETION
# ============================================================

print(
    "\n"
    + "=" * 70
)

print(
    "XGBOOST PHASE COMPLETED SUCCESSFULLY"
)

print(
    "=" * 70
)

print(
    "\nFiles created:"
)

print(
    "results/xgboost_retention_model_results.csv"
)

print(
    "results/xgboost_retention_feature_importance.csv"
)

print(
    "results/xgboost_retention_predictions.csv"
)

print(
    "results/retention_model_comparison_with_xgboost.csv"
)