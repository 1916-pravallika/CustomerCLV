import pandas as pd
import numpy as np


# ============================================================
# 1. LOAD DATA
# ============================================================

print("\n========== DATASET LOADING ==========\n")

df = pd.read_csv("data/customer_time_series.csv")

df["Date"] = pd.to_datetime(df["Date"])

print("Dataset loaded successfully")
print("Shape:", df.shape)


# ============================================================
# 2. TEMPORAL SPLIT
# ============================================================

print("\n========== TEMPORAL SPLIT ==========\n")

# Historical period:
# January 2024 - September 2024
historical = df[
    df["Date"] <= "2024-09-30"
].copy()

# Future period:
# October 2024 - December 2024
future = df[
    df["Date"] >= "2024-10-01"
].copy()

print("Historical period:")
print(
    historical["Date"].min(),
    "to",
    historical["Date"].max()
)

print("\nFuture period:")
print(
    future["Date"].min(),
    "to",
    future["Date"].max()
)

print("\nHistorical shape:", historical.shape)
print("Future shape:", future.shape)


# ============================================================
# 3. CUSTOMER BEHAVIOR FEATURES
# ============================================================

print("\n========== CUSTOMER BEHAVIOR FEATURES ==========\n")

customer_features = historical.groupby("Customer_ID").agg(

    # Transaction behavior
    total_transactions=("Transactions", "sum"),
    average_transactions=("Transactions", "mean"),

    # Spending behavior
    total_spend=("Total_Spend", "sum"),
    average_monthly_spend=("Total_Spend", "mean"),

    # Login behavior
    total_logins=("Logins", "sum"),
    average_monthly_logins=("Logins", "mean"),

    # Complaint behavior
    total_complaints=("Complaints", "sum"),
    average_monthly_complaints=("Complaints", "mean"),

    # Balance behavior
    average_balance=("Account_Balance", "mean"),
    maximum_balance=("Account_Balance", "max"),
    minimum_balance=("Account_Balance", "min")

).reset_index()


print("Customer feature shape:")
print(customer_features.shape)

print("\nCustomer features:")
print(customer_features.head())


# ============================================================
# 4. RFM FEATURES
# ============================================================

print("\n========== RFM FEATURES ==========\n")

reference_date = historical["Date"].max()

# Find the last transaction date for each customer
last_transaction_date = (
    historical[historical["Transactions"] > 0]
    .groupby("Customer_ID")["Date"]
    .max()
    .reset_index()
)

last_transaction_date.columns = [
    "Customer_ID",
    "Last_Transaction_Date"
]

# Merge last transaction date
customer_features = customer_features.merge(
    last_transaction_date,
    on="Customer_ID",
    how="left"
)

# Recency
customer_features["Recency"] = (
    reference_date -
    customer_features["Last_Transaction_Date"]
).dt.days

# Frequency
customer_features["Frequency"] = (
    customer_features["total_transactions"]
)

# Monetary value
customer_features["Monetary"] = (
    customer_features["total_spend"]
)

print("RFM features created")

print(
    customer_features[
        [
            "Customer_ID",
            "Recency",
            "Frequency",
            "Monetary"
        ]
    ].head()
)


# ============================================================
# 5. COMPLAINT RATE
# ============================================================

print("\n========== COMPLAINT RATE ==========\n")

customer_features["Complaint_Rate"] = (
    customer_features["total_complaints"] /
    customer_features["total_transactions"]
    .replace(0, np.nan)
)

customer_features["Complaint_Rate"] = (
    customer_features["Complaint_Rate"]
    .fillna(0)
)

print(
    customer_features["Complaint_Rate"].describe()
)


# ============================================================
# 6. SPENDING VOLATILITY
# ============================================================

print("\n========== SPENDING VOLATILITY ==========\n")

spend_volatility = (
    historical
    .groupby("Customer_ID")["Total_Spend"]
    .std()
    .reset_index()
)

spend_volatility.columns = [
    "Customer_ID",
    "Spend_Volatility"
]

customer_features = customer_features.merge(
    spend_volatility,
    on="Customer_ID",
    how="left"
)

customer_features["Spend_Volatility"] = (
    customer_features["Spend_Volatility"]
    .fillna(0)
)


# ============================================================
# 7. TRANSACTION VOLATILITY
# ============================================================

print("\n========== TRANSACTION VOLATILITY ==========\n")

transaction_volatility = (
    historical
    .groupby("Customer_ID")["Transactions"]
    .std()
    .reset_index()
)

transaction_volatility.columns = [
    "Customer_ID",
    "Transaction_Volatility"
]

customer_features = customer_features.merge(
    transaction_volatility,
    on="Customer_ID",
    how="left"
)

customer_features["Transaction_Volatility"] = (
    customer_features["Transaction_Volatility"]
    .fillna(0)
)


# ============================================================
# 8. LOGIN BEHAVIOR
# ============================================================

print("\n========== LOGIN BEHAVIOR ==========\n")

customer_features["Login_Per_Transaction"] = (
    customer_features["total_logins"] /
    customer_features["total_transactions"]
    .replace(0, np.nan)
)

customer_features["Login_Per_Transaction"] = (
    customer_features["Login_Per_Transaction"]
    .fillna(0)
)


# ============================================================
# 9. CUSTOMER TENURE
# ============================================================

print("\n========== CUSTOMER TENURE ==========\n")

first_activity = (
    historical
    .groupby("Customer_ID")["Date"]
    .min()
    .reset_index()
)

first_activity.columns = [
    "Customer_ID",
    "First_Activity_Date"
]

customer_features = customer_features.merge(
    first_activity,
    on="Customer_ID",
    how="left"
)

customer_features["Tenure_Days"] = (
    reference_date -
    customer_features["First_Activity_Date"]
).dt.days


# ============================================================
# 10. FUTURE CUSTOMER BEHAVIOR
# ============================================================

print("\n========== FUTURE CUSTOMER BEHAVIOR ==========\n")

future_behavior = future.groupby("Customer_ID").agg(

    future_transactions=("Transactions", "sum"),
    future_spend=("Total_Spend", "sum"),
    future_logins=("Logins", "sum"),
    future_complaints=("Complaints", "sum"),
    future_average_balance=("Account_Balance", "mean")

).reset_index()

print("Future behavior:")
print(future_behavior.head())


# ============================================================
# 11. MERGE FUTURE BEHAVIOR
# ============================================================

print("\n========== MERGING FUTURE BEHAVIOR ==========\n")

customer_features = customer_features.merge(
    future_behavior,
    on="Customer_ID",
    how="left"
)

print("Feature dataset shape after merging future behavior:")
print(customer_features.shape)


# ============================================================
# 12. NORMALIZED FUTURE BEHAVIOR CHANGE
# ============================================================

print("\n========== NORMALIZED FUTURE BEHAVIOR CHANGE ==========\n")

# Number of months in each period
historical_months = (
    historical["Date"]
    .dt.to_period("M")
    .nunique()
)

future_months = (
    future["Date"]
    .dt.to_period("M")
    .nunique()
)

print("Historical months:", historical_months)
print("Future months:", future_months)


# ------------------------------------------------------------
# Historical monthly averages
# ------------------------------------------------------------

customer_features["historical_monthly_transactions"] = (
    customer_features["total_transactions"] /
    historical_months
)

customer_features["historical_monthly_spend"] = (
    customer_features["total_spend"] /
    historical_months
)


# ------------------------------------------------------------
# Future monthly averages
# ------------------------------------------------------------

customer_features["future_monthly_transactions"] = (
    customer_features["future_transactions"] /
    future_months
)

customer_features["future_monthly_spend"] = (
    customer_features["future_spend"] /
    future_months
)


# ------------------------------------------------------------
# Transaction change rate
# ------------------------------------------------------------

customer_features["Transaction_Change_Rate"] = (

    (
        customer_features["future_monthly_transactions"]
        -
        customer_features["historical_monthly_transactions"]
    )

    /

    customer_features[
        "historical_monthly_transactions"
    ].replace(0, np.nan)

)

customer_features["Transaction_Change_Rate"] = (
    customer_features["Transaction_Change_Rate"]
    .replace([np.inf, -np.inf], np.nan)
    .fillna(0)
)


# ------------------------------------------------------------
# Spend change rate
# ------------------------------------------------------------

customer_features["Spend_Change_Rate"] = (

    (
        customer_features["future_monthly_spend"]
        -
        customer_features["historical_monthly_spend"]
    )

    /

    customer_features[
        "historical_monthly_spend"
    ].replace(0, np.nan)

)

customer_features["Spend_Change_Rate"] = (
    customer_features["Spend_Change_Rate"]
    .replace([np.inf, -np.inf], np.nan)
    .fillna(0)
)


# ------------------------------------------------------------
# Display distributions
# ------------------------------------------------------------

print("\nTransaction change rate:")
print(
    customer_features[
        "Transaction_Change_Rate"
    ].describe()
)

print("\nSpend change rate:")
print(
    customer_features[
        "Spend_Change_Rate"
    ].describe()
)


# ============================================================
# 13. BEHAVIORAL TREND FEATURES
# ============================================================

print("\n========== BEHAVIORAL TREND FEATURES ==========\n")


def calculate_trend(group, column):

    # Time points: 0, 1, 2, ..., 8
    x = np.arange(len(group))

    # Customer's monthly values
    y = group[column].values

    # If insufficient data
    if len(y) < 2:
        return 0

    # Linear regression slope
    slope = np.polyfit(x, y, 1)[0]

    return slope


# ------------------------------------------------------------
# Transaction trend
# ------------------------------------------------------------

transaction_trend = (
    historical
    .sort_values(["Customer_ID", "Date"])
    .groupby("Customer_ID")
    .apply(
        lambda x: calculate_trend(
            x,
            "Transactions"
        ),
        include_groups=False
    )
    .reset_index(name="Transaction_Trend")
)


# ------------------------------------------------------------
# Spending trend
# ------------------------------------------------------------

spend_trend = (
    historical
    .sort_values(["Customer_ID", "Date"])
    .groupby("Customer_ID")
    .apply(
        lambda x: calculate_trend(
            x,
            "Total_Spend"
        ),
        include_groups=False
    )
    .reset_index(name="Spend_Trend")
)


# ------------------------------------------------------------
# Login trend
# ------------------------------------------------------------

login_trend = (
    historical
    .sort_values(["Customer_ID", "Date"])
    .groupby("Customer_ID")
    .apply(
        lambda x: calculate_trend(
            x,
            "Logins"
        ),
        include_groups=False
    )
    .reset_index(name="Login_Trend")
)


# ------------------------------------------------------------
# Merge trend features
# ------------------------------------------------------------

customer_features = customer_features.merge(
    transaction_trend,
    on="Customer_ID",
    how="left"
)

customer_features = customer_features.merge(
    spend_trend,
    on="Customer_ID",
    how="left"
)

customer_features = customer_features.merge(
    login_trend,
    on="Customer_ID",
    how="left"
)


print("Trend features created")

print(
    customer_features[
        [
            "Customer_ID",
            "Transaction_Trend",
            "Spend_Trend",
            "Login_Trend"
        ]
    ].head()
)


# ============================================================
# 14. FINAL FEATURE CHECK
# ============================================================

print("\n========== FINAL FEATURE CHECK ==========\n")

print("Final dataset shape:")
print(customer_features.shape)

print("\nFinal columns:")

for i, column in enumerate(
    customer_features.columns,
    start=1
):
    print(i, "->", column)


# Check missing values
print("\nMissing values:")
print(
    customer_features.isnull().sum()
    .sort_values(ascending=False)
    .head(15)
)


# ============================================================
# 15. SAVE FINAL FEATURE DATASET
# ============================================================

print("\n========== SAVING FEATURE DATASET ==========\n")

output_path = "results/customer_features.csv"

customer_features.to_csv(
    output_path,
    index=False
)

print("Feature dataset saved to:")
print(output_path)

print("\nFinal shape:")
print(customer_features.shape)


# ============================================================
# COMPLETED
# ============================================================

print("\n========================================")
print("PHASE 2 FEATURE ENGINEERING COMPLETED")
print("========================================")