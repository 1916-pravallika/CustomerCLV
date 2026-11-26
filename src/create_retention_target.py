import pandas as pd
import numpy as np

print("\n========================================")
print("PHASE 3 - RETENTION RISK TARGET")
print("========================================")

# --------------------------------------------------
# 1. LOAD FEATURE DATASET
# --------------------------------------------------

df = pd.read_csv("results/customer_features.csv")

print("\nDataset loaded successfully")
print("Shape:", df.shape)


# --------------------------------------------------
# 2. CHECK FUTURE BEHAVIOR DISTRIBUTIONS
# --------------------------------------------------

print("\n========== TRANSACTION CHANGE ==========")

print(df["Transaction_Change_Rate"].describe())


print("\n========== SPEND CHANGE ==========")

print(df["Spend_Change_Rate"].describe())


# --------------------------------------------------
# 3. DIFFERENT DECLINE THRESHOLDS
# --------------------------------------------------

transaction_thresholds = [-0.10, -0.20, -0.30, -0.40]
spend_thresholds = [-0.10, -0.20, -0.30, -0.40, -0.50]


print("\n========================================")
print("TRANSACTION DECLINE THRESHOLDS")
print("========================================")

for threshold in transaction_thresholds:

    percentage = (
        df["Transaction_Change_Rate"] <= threshold
    ).mean() * 100

    print(
        f"Decline <= {threshold * 100:.0f}% : "
        f"{percentage:.2f}% customers"
    )


print("\n========================================")
print("SPEND DECLINE THRESHOLDS")
print("========================================")

for threshold in spend_thresholds:

    percentage = (
        df["Spend_Change_Rate"] <= threshold
    ).mean() * 100

    print(
        f"Decline <= {threshold * 100:.0f}% : "
        f"{percentage:.2f}% customers"
    )


# --------------------------------------------------
# 4. COMBINED RISK CANDIDATES
# --------------------------------------------------

print("\n========================================")
print("COMBINED RISK CANDIDATES")
print("========================================")

thresholds = [
    (-0.10, -0.10),
    (-0.20, -0.20),
    (-0.30, -0.30),
    (-0.40, -0.40)
]

for transaction_threshold, spend_threshold in thresholds:

    risk = (
        (df["Transaction_Change_Rate"] <= transaction_threshold)
        &
        (df["Spend_Change_Rate"] <= spend_threshold)
    )

    percentage = risk.mean() * 100

    print(
        f"Transactions <= {transaction_threshold * 100:.0f}% "
        f"AND Spend <= {spend_threshold * 100:.0f}% "
        f": {percentage:.2f}% customers"
    )


# --------------------------------------------------
# 5. CORRELATION
# --------------------------------------------------

print("\n========================================")
print("BEHAVIOR CHANGE CORRELATION")
print("========================================")

correlation = df[
    [
        "Transaction_Change_Rate",
        "Spend_Change_Rate"
    ]
].corr()

print(correlation)


print("\n========================================")
print("TARGET ANALYSIS COMPLETED")
print("========================================")