import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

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

print("\n========================================")
print("PHASE 3A - RETENTION RISK MODEL")
print("========================================")


# ==================================================
# 1. LOAD DATA
# ==================================================

df = pd.read_csv("results/customer_features.csv")

print("\nDataset loaded")
print("Shape:", df.shape)


# ==================================================
# 2. CREATE RETENTION-RISK TARGET
# ==================================================

# A customer is considered at retention risk when
# future transaction activity decreases by at least 20%.

df["Retention_Risk"] = (
    df["Transaction_Change_Rate"] <= -0.20
).astype(int)


print("\n========================================")
print("RETENTION RISK TARGET")
print("========================================")

target_counts = df["Retention_Risk"].value_counts()

print(target_counts)

print("\nTarget percentage:")

print(
    df["Retention_Risk"]
    .value_counts(normalize=True)
    .mul(100)
)


# ==================================================
# 3. REMOVE FUTURE / LEAKAGE VARIABLES
# ==================================================

future_columns = [
    "future_transactions",
    "future_spend",
    "future_logins",
    "future_complaints",
    "future_average_balance",
    "future_monthly_transactions",
    "future_monthly_spend",
    "Transaction_Change_Rate",
    "Spend_Change_Rate",
    "Retention_Risk"
]


# ==================================================
# 4. REMOVE IDENTIFIER / DATE COLUMNS
# ==================================================

identifier_columns = [
    "Customer_ID",
    "Last_Transaction_Date",
    "First_Activity_Date"
]


# ==================================================
# 5. CREATE FEATURE MATRIX
# ==================================================

drop_columns = future_columns + identifier_columns

X = df.drop(columns=drop_columns, errors="ignore")

y = df["Retention_Risk"]


print("\n========================================")
print("FEATURE MATRIX")
print("========================================")

print("X shape:", X.shape)
print("y shape:", y.shape)

print("\nFeatures used:")

for column in X.columns:
    print("-", column)


# ==================================================
# 6. CHECK FOR MISSING VALUES
# ==================================================

print("\n========================================")
print("MISSING VALUE CHECK")
print("========================================")

print("Missing values:", X.isnull().sum().sum())


# ==================================================
# 7. TRAIN / TEST SPLIT
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print("\n========================================")
print("TRAIN / TEST SPLIT")
print("========================================")

print("Training samples:", X_train.shape[0])
print("Testing samples :", X_test.shape[0])


# ==================================================
# 8. LOGISTIC REGRESSION
# ==================================================

print("\n========================================")
print("LOGISTIC REGRESSION")
print("========================================")

logistic_model = Pipeline([
    (
        "scaler",
        StandardScaler()
    ),
    (
        "model",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        )
    )
])


logistic_model.fit(X_train, y_train)

logistic_predictions = logistic_model.predict(X_test)

logistic_probabilities = logistic_model.predict_proba(X_test)[:, 1]


# ==================================================
# 9. RANDOM FOREST
# ==================================================

print("\n========================================")
print("RANDOM FOREST")
print("========================================")

random_forest_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)


random_forest_model.fit(X_train, y_train)

rf_predictions = random_forest_model.predict(X_test)

rf_probabilities = random_forest_model.predict_proba(X_test)[:, 1]


# ==================================================
# 10. GRADIENT BOOSTING
# ==================================================

print("\n========================================")
print("GRADIENT BOOSTING")
print("========================================")

gradient_model = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)


gradient_model.fit(X_train, y_train)

gradient_predictions = gradient_model.predict(X_test)

gradient_probabilities = gradient_model.predict_proba(X_test)[:, 1]


# ==================================================
# 11. EVALUATION FUNCTION
# ==================================================

def evaluate_model(
    model_name,
    actual,
    predictions,
    probabilities
):

    print("\n----------------------------------------")
    print(model_name)
    print("----------------------------------------")

    accuracy = accuracy_score(
        actual,
        predictions
    )

    precision = precision_score(
        actual,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        actual,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        actual,
        predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        actual,
        probabilities
    )

    pr_auc = average_precision_score(
        actual,
        probabilities
    )

    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))
    print("ROC-AUC  :", round(roc_auc, 4))
    print("PR-AUC   :", round(pr_auc, 4))

    print("\nConfusion Matrix:")

    print(
        confusion_matrix(
            actual,
            predictions
        )
    )

    return {
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc
    }


# ==================================================
# 12. EVALUATE ALL MODELS
# ==================================================

results = []

results.append(
    evaluate_model(
        "Logistic Regression",
        y_test,
        logistic_predictions,
        logistic_probabilities
    )
)

results.append(
    evaluate_model(
        "Random Forest",
        y_test,
        rf_predictions,
        rf_probabilities
    )
)

results.append(
    evaluate_model(
        "Gradient Boosting",
        y_test,
        gradient_predictions,
        gradient_probabilities
    )
)


# ==================================================
# 13. MODEL COMPARISON
# ==================================================

results_df = pd.DataFrame(results)


print("\n========================================")
print("MODEL COMPARISON")
print("========================================")

print(
    results_df.to_string(
        index=False
    )
)


# ==================================================
# 14. RANDOM FOREST FEATURE IMPORTANCE
# ==================================================

print("\n========================================")
print("RANDOM FOREST FEATURE IMPORTANCE")
print("========================================")

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": random_forest_model.feature_importances_
})


feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)


print(
    feature_importance.to_string(
        index=False
    )
)


# ==================================================
# 15. SAVE RESULTS
# ==================================================

# ==================================================
# 15. SAVE RESULTS
# ==================================================

results_df.to_csv(
    "results/retention_model_comparison.csv",
    index=False
)

feature_importance.to_csv(
    "results/retention_feature_importance.csv",
    index=False
)


# ==================================================
# 16. SAVE CUSTOMER RISK SCORES
# ==================================================

risk_output = df[
    [
        "Customer_ID",
        "Retention_Risk"
    ]
].copy()


risk_output["Logistic_Risk_Probability"] = (
    logistic_model.predict_proba(X)[:, 1]
)

risk_output["Random_Forest_Risk_Probability"] = (
    random_forest_model.predict_proba(X)[:, 1]
)

risk_output["Gradient_Boosting_Risk_Probability"] = (
    gradient_model.predict_proba(X)[:, 1]
)


risk_output.to_csv(
    "results/customer_retention_risk_scores.csv",
    index=False
)


print("\n========================================")
print("PHASE 3A COMPLETED")
print("========================================")

print("\nFiles created:")

print(
    "1. results/retention_model_comparison.csv"
)

print(
    "2. results/retention_feature_importance.csv"
)

print(
    "3. results/customer_retention_risk_scores.csv"
)

results_df.to_csv(
    "results/retention_model_comparison.csv",
    index=False
)

feature_importance.to_csv(
    "results/retention_feature_importance.csv",
    index=False
)


# ==================================================
# 16. SAVE CUSTOMER RISK SCORES
# ==================================================

risk_output = df[
    [
        "Customer_ID",
        "Retention_Risk"
    ]
].copy()


risk_output["Logistic_Risk_Probability"] = (
    logistic_model.predict_proba(X)[:, 1]
)

risk_output["Random_Forest_Risk_Probability"] = (
    random_forest_model.predict_proba(X)[:, 1]
)

risk_output["Gradient_Boosting_Risk_Probability"] = (
    gradient_model.predict_proba(X)[:, 1]
)


risk_output.to_csv(
    "results/customer_retention_risk_scores.csv",
    index=False
)


print("\n========================================")
print("PHASE 3A COMPLETED")
print("========================================")

print("\nFiles created:")

print(
    "1. results/retention_model_comparison.csv"
)

print(
    "2. results/retention_feature_importance.csv"
)

print(
    "3. results/customer_retention_risk_scores.csv"
)