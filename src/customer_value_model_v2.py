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
print("PHASE 4B - IMPROVED CUSTOMER VALUE PREDICTION")
print("========================================")


# ==================================================
# 1. LOAD ORIGINAL MONTHLY DATA
# ==================================================

df = pd.read_csv(
    "data/customer_time_series.csv"
)

df["Date"] = pd.to_datetime(df["Date"])

print("\nDataset loaded successfully")
print("Shape:", df.shape)


# ==================================================
# 2. DEFINE HISTORICAL AND FUTURE PERIODS
# ==================================================

historical = df[
    df["Date"] <= "2024-09-30"
].copy()

future = df[
    df["Date"] >= "2024-10-01"
].copy()


print("\n========================================")
print("TEMPORAL SPLIT")
print("========================================")

print(
    "Historical:",
    historical["Date"].min(),
    "to",
    historical["Date"].max()
)

print(
    "Future:",
    future["Date"].min(),
    "to",
    future["Date"].max()
)

print(
    "Historical shape:",
    historical.shape
)

print(
    "Future shape:",
    future.shape
)


# ==================================================
# 3. CREATE FUTURE CUSTOMER VALUE TARGET
# ==================================================

future_value = (
    future
    .groupby("Customer_ID")["Total_Spend"]
    .sum()
    .reset_index()
)

future_value = future_value.rename(
    columns={
        "Total_Spend": "Future_Value"
    }
)


# ==================================================
# 4. CREATE HISTORICAL CUSTOMER FEATURES
# ==================================================

historical_features = (
    historical
    .groupby("Customer_ID")
    .agg(
        Total_Transactions=(
            "Transactions",
            "sum"
        ),

        Average_Transactions=(
            "Transactions",
            "mean"
        ),

        Total_Spend=(
            "Total_Spend",
            "sum"
        ),

        Average_Monthly_Spend=(
            "Total_Spend",
            "mean"
        ),

        Total_Logins=(
            "Logins",
            "sum"
        ),

        Average_Monthly_Logins=(
            "Logins",
            "mean"
        ),

        Total_Complaints=(
            "Complaints",
            "sum"
        ),

        Average_Monthly_Complaints=(
            "Complaints",
            "mean"
        ),

        Average_Balance=(
            "Account_Balance",
            "mean"
        ),

        Maximum_Balance=(
            "Account_Balance",
            "max"
        ),

        Minimum_Balance=(
            "Account_Balance",
            "min"
        )
    )
    .reset_index()
)


# ==================================================
# 5. CREATE RECENT 3-MONTH FEATURES
# ==================================================

recent = historical[
    historical["Date"] >= "2024-07-01"
].copy()


recent_features = (
    recent
    .groupby("Customer_ID")
    .agg(
        Recent_Transactions=(
            "Transactions",
            "sum"
        ),

        Recent_Average_Transactions=(
            "Transactions",
            "mean"
        ),

        Recent_Spend=(
            "Total_Spend",
            "sum"
        ),

        Recent_Average_Spend=(
            "Total_Spend",
            "mean"
        ),

        Recent_Logins=(
            "Logins",
            "sum"
        ),

        Recent_Average_Logins=(
            "Logins",
            "mean"
        ),

        Recent_Complaints=(
            "Complaints",
            "sum"
        ),

        Recent_Average_Balance=(
            "Account_Balance",
            "mean"
        )
    )
    .reset_index()
)


# ==================================================
# 6. CREATE RECENT MONTH FEATURES
# ==================================================

recent_pivot = recent.pivot(
    index="Customer_ID",
    columns="Date",
    values=[
        "Transactions",
        "Total_Spend",
        "Logins"
    ]
)


recent_pivot.columns = [
    f"{feature}_{date.strftime('%Y_%m')}"
    for feature, date in recent_pivot.columns
]

recent_pivot = recent_pivot.reset_index()


# ==================================================
# 7. CREATE RECENT SPEND / TRANSACTION TRENDS
# ==================================================

trend_rows = []

for customer_id, group in recent.groupby(
    "Customer_ID"
):

    group = group.sort_values("Date")

    x = np.arange(len(group))

    transaction_slope = np.polyfit(
        x,
        group["Transactions"].values,
        1
    )[0]

    spend_slope = np.polyfit(
        x,
        group["Total_Spend"].values,
        1
    )[0]

    login_slope = np.polyfit(
        x,
        group["Logins"].values,
        1
    )[0]

    trend_rows.append({
        "Customer_ID": customer_id,
        "Recent_Transaction_Trend": transaction_slope,
        "Recent_Spend_Trend": spend_slope,
        "Recent_Login_Trend": login_slope
    })


recent_trends = pd.DataFrame(
    trend_rows
)


# ==================================================
# 8. MERGE HISTORICAL + RECENT FEATURES
# ==================================================

features = historical_features.merge(
    recent_features,
    on="Customer_ID",
    how="left"
)

features = features.merge(
    recent_pivot,
    on="Customer_ID",
    how="left"
)

features = features.merge(
    recent_trends,
    on="Customer_ID",
    how="left"
)


# ==================================================
# 9. CREATE SIMPLE BASELINE
# ==================================================

# Baseline:
# Predict Oct-Dec spend using Jul-Sep average
# monthly spend multiplied by 3.

features["Baseline_Future_Value"] = (
    features["Recent_Average_Spend"] * 3
)


# ==================================================
# 10. MERGE TARGET
# ==================================================

dataset = features.merge(
    future_value,
    on="Customer_ID",
    how="inner"
)


print("\n========================================")
print("FINAL VALUE DATASET")
print("========================================")

print(
    "Shape:",
    dataset.shape
)


# ==================================================
# 11. DISPLAY TARGET
# ==================================================

print("\nFuture customer value statistics:")

print(
    dataset["Future_Value"].describe()
)


# ==================================================
# 12. CREATE FEATURE MATRIX
# ==================================================

drop_columns = [
    "Customer_ID",
    "Future_Value",
    "Baseline_Future_Value"
]


X = dataset.drop(
    columns=drop_columns
)

y = dataset["Future_Value"]


print("\n========================================")
print("FEATURE MATRIX")
print("========================================")

print("X shape:", X.shape)

print("Number of features:", len(X.columns))


# ==================================================
# 13. MISSING VALUE CHECK
# ==================================================

print("\n========================================")
print("MISSING VALUE CHECK")
print("========================================")

print(
    "Missing values:",
    X.isnull().sum().sum()
)


# ==================================================
# 14. TRAIN / TEST SPLIT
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
    len(X_train)
)

print(
    "Testing samples:",
    len(X_test)
)


# ==================================================
# 15. BASELINE EVALUATION
# ==================================================

baseline_predictions = (
    dataset.loc[
        X_test.index,
        "Baseline_Future_Value"
    ]
)


baseline_mae = mean_absolute_error(
    y_test,
    baseline_predictions
)

baseline_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        baseline_predictions
    )
)

baseline_r2 = r2_score(
    y_test,
    baseline_predictions
)


print("\n========================================")
print("BASELINE MODEL")
print("========================================")

print(
    "MAE :",
    round(baseline_mae, 2)
)

print(
    "RMSE:",
    round(baseline_rmse, 2)
)

print(
    "R²  :",
    round(baseline_r2, 4)
)


# ==================================================
# 16. LINEAR REGRESSION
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


linear_predictions = linear_model.predict(
    X_test
)


# ==================================================
# 17. RANDOM FOREST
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


rf_predictions = random_forest_model.predict(
    X_test
)


# ==================================================
# 18. GRADIENT BOOSTING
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


gradient_predictions = gradient_model.predict(
    X_test
)


# ==================================================
# 19. EVALUATION FUNCTION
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
# 20. EVALUATE ALL MODELS
# ==================================================

results = []


results.append({
    "Model": "3-Month Recent Spend Baseline",
    "MAE": baseline_mae,
    "RMSE": baseline_rmse,
    "R2": baseline_r2
})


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
# 21. MODEL COMPARISON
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
# 22. RANDOM FOREST FEATURE IMPORTANCE
# ==================================================

print("\n========================================")
print("RANDOM FOREST FEATURE IMPORTANCE")
print("========================================")


rf_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance":
        random_forest_model.feature_importances_
})


rf_importance = rf_importance.sort_values(
    by="Importance",
    ascending=False
)


print(
    rf_importance.to_string(
        index=False
    )
)


# ==================================================
# 23. GRADIENT BOOSTING FEATURE IMPORTANCE
# ==================================================

print("\n========================================")
print("GRADIENT BOOSTING FEATURE IMPORTANCE")
print("========================================")


gb_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance":
        gradient_model.feature_importances_
})


gb_importance = gb_importance.sort_values(
    by="Importance",
    ascending=False
)


print(
    gb_importance.to_string(
        index=False
    )
)


# ==================================================
# 24. SAVE MODEL RESULTS
# ==================================================

results_df.to_csv(
    "results/customer_value_model_comparison_v2.csv",
    index=False
)


# ==================================================
# 25. SAVE FEATURE IMPORTANCE
# ==================================================

rf_importance.to_csv(
    "results/customer_value_feature_importance_rf_v2.csv",
    index=False
)

gb_importance.to_csv(
    "results/customer_value_feature_importance_gb_v2.csv",
    index=False
)


# ==================================================
# 26. CREATE PREDICTIONS FOR ALL CUSTOMERS
# ==================================================

all_linear_predictions = (
    linear_model.predict(X)
)

all_rf_predictions = (
    random_forest_model.predict(X)
)

all_gb_predictions = (
    gradient_model.predict(X)
)


value_predictions = dataset[
    [
        "Customer_ID",
        "Future_Value",
        "Baseline_Future_Value"
    ]
].copy()


value_predictions[
    "Predicted_Value_Linear"
] = all_linear_predictions


value_predictions[
    "Predicted_Value_RF"
] = all_rf_predictions


value_predictions[
    "Predicted_Value_GB"
] = all_gb_predictions


# ==================================================
# 27. CALCULATE RANDOM FOREST ERROR
# ==================================================

value_predictions[
    "RF_Error"
] = (
    value_predictions["Future_Value"]
    -
    value_predictions["Predicted_Value_RF"]
)


# ==================================================
# 28. SAVE CUSTOMER VALUE PREDICTIONS
# ==================================================

value_predictions.to_csv(
    "results/customer_value_predictions_v2.csv",
    index=False
)


# ==================================================
# 29. FINAL OUTPUT
# ==================================================

print("\n========================================")
print("PHASE 4B COMPLETED")
print("========================================")

print("\nFiles created:")

print(
    "1. results/customer_value_model_comparison_v2.csv"
)

print(
    "2. results/customer_value_feature_importance_rf_v2.csv"
)

print(
    "3. results/customer_value_feature_importance_gb_v2.csv"
)

print(
    "4. results/customer_value_predictions_v2.csv"
)

print("\n========================================")
print("IMPROVED CUSTOMER VALUE PREDICTION COMPLETE")
print("========================================")