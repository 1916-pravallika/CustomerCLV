import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------------------------
# 1. SETTINGS
# --------------------------------------------------

pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 100)


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

print("\n========== DATASET LOADING ==========\n")

df = pd.read_csv("./data/customer_time_series.csv")

print("Dataset loaded successfully")
print("Shape:", df.shape)


# --------------------------------------------------
# 3. COLUMN INFORMATION
# --------------------------------------------------

print("\n========== COLUMNS ==========\n")

print("Number of columns:", len(df.columns))

for i, column in enumerate(df.columns, start=1):
    print(i, "->", column)


# --------------------------------------------------
# 4. FIRST 5 RECORDS
# --------------------------------------------------

print("\n========== FIRST 5 RECORDS ==========\n")

print(df.head())


# --------------------------------------------------
# 5. DATA TYPES
# --------------------------------------------------

print("\n========== DATA TYPES ==========\n")

print(df.dtypes)


# --------------------------------------------------
# 6. CONVERT DATE
# --------------------------------------------------

print("\n========== DATE INFORMATION ==========\n")

df["Date"] = pd.to_datetime(df["Date"])

print("Date conversion completed")
print("Minimum date:", df["Date"].min())
print("Maximum date:", df["Date"].max())


# --------------------------------------------------
# 7. MISSING VALUES
# --------------------------------------------------

print("\n========== MISSING VALUES ==========\n")

missing = df.isnull().sum()

missing_table = pd.DataFrame({
    "Missing_Count": missing,
    "Missing_Percentage": (missing / len(df)) * 100
})

print(missing_table)


# --------------------------------------------------
# 8. DUPLICATES
# --------------------------------------------------

print("\n========== DUPLICATE ANALYSIS ==========\n")

print("Duplicate rows:", df.duplicated().sum())

print(
    "Duplicate Customer-Date records:",
    df.duplicated(["Customer_ID", "Date"]).sum()
)


# --------------------------------------------------
# 9. CUSTOMER STRUCTURE
# --------------------------------------------------

print("\n========== CUSTOMER STRUCTURE ==========\n")

customer_counts = df.groupby("Customer_ID").size()

print("Number of customers:", customer_counts.size)

print("\nRecords per customer:")
print(customer_counts.describe())


# --------------------------------------------------
# 10. MONTHLY COVERAGE
# --------------------------------------------------

print("\n========== MONTHLY COVERAGE ==========\n")

monthly_counts = (
    df.groupby(df["Date"].dt.to_period("M"))
      .size()
)

print(monthly_counts)


# --------------------------------------------------
# 11. BEHAVIOR VARIABLES
# --------------------------------------------------

print("\n========== BEHAVIOR SUMMARY ==========\n")

behavior_columns = [
    "Transactions",
    "Total_Spend",
    "Logins",
    "Complaints",
    "Account_Balance"
]

print(df[behavior_columns].describe())


# --------------------------------------------------
# 12. ACCOUNT TYPES
# --------------------------------------------------

print("\n========== ACCOUNT TYPES ==========\n")

print(df["Account_Type"].value_counts())


# --------------------------------------------------
# 13. CUSTOMER LEVEL SUMMARY
# --------------------------------------------------

print("\n========== CUSTOMER LEVEL SUMMARY ==========\n")

customer_summary = df.groupby("Customer_ID").agg(
    total_transactions=("Transactions", "sum"),
    total_spend=("Total_Spend", "sum"),
    average_monthly_spend=("Total_Spend", "mean"),
    average_monthly_transactions=("Transactions", "mean"),
    total_logins=("Logins", "sum"),
    total_complaints=("Complaints", "sum"),
    average_balance=("Account_Balance", "mean"),
    max_balance=("Account_Balance", "max")
).reset_index()

print(customer_summary.head())

print("\nCustomer-level dataset shape:")
print(customer_summary.shape)


# --------------------------------------------------
# 14. END
# --------------------------------------------------

print("\n========================================")
print("PHASE 1 DATA AUDIT COMPLETED")
print("========================================")