import pandas as pd
import numpy as np


print("\n========================================")
print("PHASE 5 - CUSTOMER VALUE SCORE")
print("========================================")


# ==================================================
# 1. LOAD ORIGINAL DATA
# ==================================================

df = pd.read_csv(
    "data/customer_time_series.csv"
)

df["Date"] = pd.to_datetime(df["Date"])


print("\nDataset loaded successfully")
print("Shape:", df.shape)


# ==================================================
# 2. USE HISTORICAL PERIOD ONLY
# ==================================================

historical = df[
    df["Date"] <= "2024-09-30"
].copy()


print("\n========================================")
print("HISTORICAL PERIOD")
print("========================================")

print(
    historical["Date"].min(),
    "to",
    historical["Date"].max()
)

print(
    "Historical shape:",
    historical.shape
)


# ==================================================
# 3. CUSTOMER-LEVEL HISTORICAL FEATURES
# ==================================================

customer = (
    historical
    .groupby("Customer_ID")
    .agg(
        Total_Spend=(
            "Total_Spend",
            "sum"
        ),

        Average_Monthly_Spend=(
            "Total_Spend",
            "mean"
        ),

        Total_Transactions=(
            "Transactions",
            "sum"
        ),

        Average_Monthly_Transactions=(
            "Transactions",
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

        Average_Balance=(
            "Account_Balance",
            "mean"
        ),

        Maximum_Balance=(
            "Account_Balance",
            "max"
        ),

        Total_Complaints=(
            "Complaints",
            "sum"
        )
    )
    .reset_index()
)


print("\n========================================")
print("CUSTOMER FEATURES")
print("========================================")

print(
    "Customer shape:",
    customer.shape
)


# ==================================================
# 4. PERCENTILE NORMALIZATION
# ==================================================

# Convert each component into a 0-100 percentile score.
#
# rank(pct=True) means:
#
# 0.10 → approximately bottom 10%
# 0.50 → approximately middle
# 0.90 → approximately top 10%


customer["Spend_Score"] = (
    customer["Total_Spend"]
    .rank(pct=True)
    * 100
)


customer["Transaction_Score"] = (
    customer["Total_Transactions"]
    .rank(pct=True)
    * 100
)


customer["Engagement_Score"] = (
    customer["Total_Logins"]
    .rank(pct=True)
    * 100
)


customer["Balance_Score"] = (
    customer["Average_Balance"]
    .rank(pct=True)
    * 100
)


# ==================================================
# 5. CUSTOMER VALUE SCORE
# ==================================================

# Weighted score:
#
# Spend       = 40%
# Transactions = 25%
# Engagement  = 20%
# Balance     = 15%

customer["Customer_Value_Score"] = (
    0.40 * customer["Spend_Score"]
    +
    0.25 * customer["Transaction_Score"]
    +
    0.20 * customer["Engagement_Score"]
    +
    0.15 * customer["Balance_Score"]
)


# ==================================================
# 6. VALUE SEGMENTS
# ==================================================

def assign_value_segment(score):

    if score < 33.33:
        return "Low Value"

    elif score < 66.67:
        return "Medium Value"

    else:
        return "High Value"


customer["Value_Segment"] = (
    customer["Customer_Value_Score"]
    .apply(assign_value_segment)
)


# ==================================================
# 7. CUSTOMER VALUE STATISTICS
# ==================================================

print("\n========================================")
print("CUSTOMER VALUE SCORE STATISTICS")
print("========================================")

print(
    customer["Customer_Value_Score"].describe()
)


# ==================================================
# 8. VALUE SEGMENT DISTRIBUTION
# ==================================================

print("\n========================================")
print("VALUE SEGMENT DISTRIBUTION")
print("========================================")

segment_counts = (
    customer["Value_Segment"]
    .value_counts()
    .sort_index()
)

print(segment_counts)


print("\nValue segment percentages:")

segment_percentages = (
    customer["Value_Segment"]
    .value_counts(
        normalize=True
    )
    .mul(100)
)

print(segment_percentages)


# ==================================================
# 9. COMPONENT SCORE STATISTICS
# ==================================================

print("\n========================================")
print("COMPONENT SCORE STATISTICS")
print("========================================")

score_columns = [
    "Spend_Score",
    "Transaction_Score",
    "Engagement_Score",
    "Balance_Score",
    "Customer_Value_Score"
]


print(
    customer[score_columns].describe()
)


# ==================================================
# 10. TOP VALUE CUSTOMERS
# ==================================================

print("\n========================================")
print("TOP 10 HIGH-VALUE CUSTOMERS")
print("========================================")

top_customers = (
    customer
    .sort_values(
        "Customer_Value_Score",
        ascending=False
    )
    .head(10)
)


print(
    top_customers[
        [
            "Customer_ID",
            "Total_Spend",
            "Total_Transactions",
            "Total_Logins",
            "Average_Balance",
            "Customer_Value_Score",
            "Value_Segment"
        ]
    ].to_string(
        index=False
    )
)


# ==================================================
# 11. LOW-VALUE CUSTOMERS
# ==================================================

print("\n========================================")
print("BOTTOM 10 VALUE CUSTOMERS")
print("========================================")

bottom_customers = (
    customer
    .sort_values(
        "Customer_Value_Score",
        ascending=True
    )
    .head(10)
)


print(
    bottom_customers[
        [
            "Customer_ID",
            "Total_Spend",
            "Total_Transactions",
            "Total_Logins",
            "Average_Balance",
            "Customer_Value_Score",
            "Value_Segment"
        ]
    ].to_string(
        index=False
    )
)


# ==================================================
# 12. SAVE CUSTOMER VALUE SCORES
# ==================================================

output_columns = [
    "Customer_ID",
    "Total_Spend",
    "Average_Monthly_Spend",
    "Total_Transactions",
    "Average_Monthly_Transactions",
    "Total_Logins",
    "Average_Monthly_Logins",
    "Average_Balance",
    "Maximum_Balance",
    "Total_Complaints",
    "Spend_Score",
    "Transaction_Score",
    "Engagement_Score",
    "Balance_Score",
    "Customer_Value_Score",
    "Value_Segment"
]


customer[
    output_columns
].to_csv(
    "results/customer_value_scores.csv",
    index=False
)


# ==================================================
# 13. FINAL OUTPUT
# ==================================================

print("\n========================================")
print("PHASE 5 COMPLETED")
print("========================================")

print("\nFile created:")

print(
    "results/customer_value_scores.csv"
)

print("\n========================================")
print("CUSTOMER VALUE SCORING COMPLETE")
print("========================================")