import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


print("\n========================================")
print("PHASE 4 - CUSTOMER VALUE PREDICTION")
print("========================================")


# ==================================================
# 1. LOAD DATA
# ==================================================

df = pd.read_csv(
    "results/customer_features.csv"
)

print("\nDataset loaded successfully")
print("Shape:", df.shape)


# ==================================================
# 2. DEFINE CUSTOMER VALUE TARGET
# ==================================================

# Future customer value is defined as the customer's
# total spend during Oct-Dec 2024.

target = "future_spend"

y = df[target]


print("\n========================================")
print("CUSTOMER VALUE TARGET")
print("========================================")

print("Target:", target)

print("\nFuture spend statistics:")

print(y.describe())


# ==================================================
# 3. REMOVE FUTURE INFORMATION
# ==================================================

# These variables are generated from the future period
# and therefore must NOT be given to the model.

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
# 4. REMOVE IDENTIFIERS AND DATE VARIABLES
# ==================================================

identifier_columns = [
    "Customer_ID",
    "Last_Transaction_Date",
    "First_Activity_Date"
]


# ==================================================
# 5. CREATE FEATURE MATRIX
# ==================================================

drop_columns = (
    future_columns
    + identifier_columns
)


X = df.drop(
    columns=drop_columns,
    errors="ignore"
)


print("\n========================================")
print("FEATURE MATRIX")
print("========================================")

print("X shape:", X.shape)
print("y shape:", y.shape)

print("\nFeatures used:")

for column in X.columns:
    print("-", column)


# ==================================================
# 6. MISSING VALUE CHECK
# ==================================================

print("\n========================================")
print("MISSING VALUE CHECK")
print("========================================")

print(
    "Missing values:",
    X.isnull().sum().sum()
)


# ==================================================
# 7. TRAIN / TEST SPLIT
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


print("\n========================================")
print("TRAIN / TEST SPLIT")
print("========================================")

print(
    "Training samples:",
    X_train.shape[0]
)

print(
    "Testing samples:",
    X_test.shape[0]
)


# ==================================================
# 8. LINEAR REGRESSION
# ==================================================

print("\n========================================")
print("LINEAR REGRESSION")
print("========================================")


linear_model = Pipeline([
    (
        "scaler",
        StandardScaler()
    ),
    (
        "model",
        LinearRegression()
    )
])


linear_model.fit(
    X_train,
    y_train
)


linear_predictions = (
    linear_model.predict(X_test)
)


# ==================================================
# 9. RANDOM FOREST REGRESSOR
# ==================================================

print("\n========================================")
print("RANDOM FOREST REGRESSOR")
print("========================================")


random_forest_model = RandomForestRegressor(
    n_estimators=300,
    max_depth=12,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)


random_forest_model.fit(
    X_train,
    y_train
)


rf_predictions = (
    random_forest_model.predict(X_test)
)


# ==================================================
# 10. GRADIENT BOOSTING REGRESSOR
# ==================================================

print("\n========================================")
print("GRADIENT BOOSTING REGRESSOR")
print("========================================")


gradient_model = GradientBoostingRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)


gradient_model.fit(
    X_train,
    y_train
)


gradient_predictions = (
    gradient_model.predict(X_test)
)


# ==================================================
# 11. EVALUATION FUNCTION
# ==================================================

def evaluate_model(
    model_name,
    actual,
    predictions
):

    mae = mean_absolute_error(
        actual,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predictions
        )
    )

    r2 = r2_score(
        actual,
        predictions
    )

    print("\n----------------------------------------")
    print(model_name)
    print("----------------------------------------")

    print(
        "MAE :",
        round(mae, 2)
    )

    print(
        "RMSE:",
        round(rmse, 2)
    )

    print(
        "R²  :",
        round(r2, 4)
    )

    return {
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


# ==================================================
# 12. EVALUATE MODELS
# ==================================================

results = []


results.append(
    evaluate_model(
        "Linear Regression",
        y_test,
        linear_predictions
    )
)


results.append(
    evaluate_model(
        "Random Forest",
        y_test,
        rf_predictions
    )
)


results.append(
    evaluate_model(
        "Gradient Boosting",
        y_test,
        gradient_predictions
    )
)


# ==================================================
# 13. MODEL COMPARISON
# ==================================================

results_df = pd.DataFrame(
    results
)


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
    "Importance":
        random_forest_model.feature_importances_
})


feature_importance = (
    feature_importance
    .sort_values(
        by="Importance",
        ascending=False
    )
)


print(
    feature_importance.to_string(
        index=False
    )
)


# ==================================================
# 15. GRADIENT BOOSTING FEATURE IMPORTANCE
# ==================================================

print("\n========================================")
print("GRADIENT BOOSTING FEATURE IMPORTANCE")
print("========================================")


gradient_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance":
        gradient_model.feature_importances_
})


gradient_importance = (
    gradient_importance
    .sort_values(
        by="Importance",
        ascending=False
    )
)


print(
    gradient_importance.to_string(
        index=False
    )
)


# ==================================================
# 16. SAVE MODEL COMPARISON
# ==================================================

results_df.to_csv(
    "results/customer_value_model_comparison.csv",
    index=False
)


# ==================================================
# 17. SAVE FEATURE IMPORTANCE
# ==================================================

feature_importance.to_csv(
    "results/customer_value_feature_importance_rf.csv",
    index=False
)


gradient_importance.to_csv(
    "results/customer_value_feature_importance_gb.csv",
    index=False
)


# ==================================================
# 18. SAVE CUSTOMER VALUE PREDICTIONS
# ==================================================

value_predictions = df[
    [
        "Customer_ID",
        "future_spend"
    ]
].copy()


value_predictions[
    "Predicted_Value_Linear"
] = linear_model.predict(X)


value_predictions[
    "Predicted_Value_RF"
] = random_forest_model.predict(X)


value_predictions[
    "Predicted_Value_GB"
] = gradient_model.predict(X)


value_predictions[
    "RF_Prediction_Error"
] = (
    value_predictions["future_spend"]
    -
    value_predictions["Predicted_Value_RF"]
)


value_predictions.to_csv(
    "results/customer_value_predictions.csv",
    index=False
)


# ==================================================
# 19. FINAL OUTPUT
# ==================================================

print("\n========================================")
print("PHASE 4 COMPLETED")
print("========================================")

print("\nFiles created:")

print(
    "1. results/customer_value_model_comparison.csv"
)

print(
    "2. results/customer_value_feature_importance_rf.csv"
)

print(
    "3. results/customer_value_feature_importance_gb.csv"
)

print(
    "4. results/customer_value_predictions.csv"
)

print("\n========================================")
print("CUSTOMER VALUE PREDICTION COMPLETE")
print("========================================")