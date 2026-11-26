# ============================================================
# PHASE 3 - K-PROTOTYPES CUSTOMER SEGMENTATION
# Customer Retention Analytics
# ============================================================

import os
import warnings
import numpy as np
import pandas as pd

from kmodes.kprototypes import KPrototypes
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

CUSTOMER_FEATURES_PATH = "results/customer_features.csv"
RAW_DATA_PATH = "data/customer_time_series.csv"

EVALUATION_OUTPUT = "results/kprototypes_cluster_evaluation.csv"
SEGMENT_OUTPUT = "results/customer_segments.csv"
PROFILE_OUTPUT = "results/customer_segment_profiles.csv"

RANDOM_STATE = 42

# We will evaluate several possible cluster counts.
K_VALUES = [2, 3, 4, 5, 6]

# Final practical/interpretable number of clusters.
FINAL_K = 4


# ============================================================
# CREATE RESULTS DIRECTORY
# ============================================================

os.makedirs("results", exist_ok=True)


print("=" * 70)
print("PHASE 3 - K-PROTOTYPES CUSTOMER SEGMENTATION")
print("=" * 70)


# ============================================================
# 1. LOAD CUSTOMER FEATURES
# ============================================================

print("\nLoading customer features...")

df = pd.read_csv(CUSTOMER_FEATURES_PATH)

print("Dataset shape:", df.shape)

print("\nColumns available:")
print(df.columns.tolist())

print("\nNumber of customers:")
print(df["Customer_ID"].nunique())


# ============================================================
# 2. LOAD ACCOUNT TYPE FROM ORIGINAL DATA
# ============================================================

print("\n" + "-" * 70)
print("RESTORING ACCOUNT_TYPE FROM ORIGINAL DATA")
print("-" * 70)

raw_df = pd.read_csv(RAW_DATA_PATH)

print("Raw dataset shape:", raw_df.shape)

if "Customer_ID" not in raw_df.columns:
    raise ValueError("Customer_ID was not found in the raw dataset.")

if "Account_Type" not in raw_df.columns:
    raise ValueError("Account_Type was not found in the raw dataset.")


# Keep one Account_Type record per customer.
account_type_df = (
    raw_df[["Customer_ID", "Account_Type"]]
    .drop_duplicates(subset=["Customer_ID"])
)

print(
    "Unique customers in Account_Type data:",
    account_type_df["Customer_ID"].nunique()
)

print("\nAccount Type distribution:")
print(account_type_df["Account_Type"].value_counts())


# ============================================================
# 3. MERGE ACCOUNT TYPE WITH CUSTOMER FEATURES
# ============================================================

df = df.merge(
    account_type_df,
    on="Customer_ID",
    how="left"
)

print("\nDataset shape after adding Account_Type:", df.shape)

missing_account_type = df["Account_Type"].isna().sum()

if missing_account_type > 0:
    raise ValueError(
        f"Account_Type is missing for {missing_account_type} customers."
    )

print("Account_Type successfully added.")


# ============================================================
# 4. DEFINE FEATURES FOR K-PROTOTYPES
# ============================================================

# Categorical feature
categorical_features = [
    "Account_Type"
]


# Historical numerical features only.
#
# Future variables are deliberately NOT included because they
# would introduce information leakage into segmentation.

numerical_features = [
    "total_transactions",
    "average_transactions",

    "total_spend",
    "average_monthly_spend",

    "total_logins",
    "average_monthly_logins",

    "total_complaints",
    "average_monthly_complaints",

    "average_balance",
    "maximum_balance",
    "minimum_balance",

    "Complaint_Rate",
    "Spend_Volatility",
    "Transaction_Volatility",
    "Login_Per_Transaction",

    "Tenure_Days",

    "Transaction_Trend",
    "Spend_Trend",
    "Login_Trend",

    "historical_monthly_transactions",
    "historical_monthly_spend"
]


# ============================================================
# 5. CHECK FEATURES
# ============================================================

print("\nCategorical features used:")
print(categorical_features)

print("\nNumerical features used:")
print(numerical_features)


all_required_features = (
    ["Customer_ID"]
    + categorical_features
    + numerical_features
)

missing_features = [
    column
    for column in all_required_features
    if column not in df.columns
]

if missing_features:
    raise ValueError(
        "The following required columns are missing:\n"
        + str(missing_features)
    )


# ============================================================
# 6. HANDLE MISSING VALUES
# ============================================================

print("\nChecking missing values...")

missing_before = df[
    categorical_features + numerical_features
].isnull().sum().sum()

print("Missing values before handling:", missing_before)


# Numerical missing values -> median
for column in numerical_features:
    if df[column].isnull().any():
        df[column] = df[column].fillna(
            df[column].median()
        )


# Categorical missing values -> mode
for column in categorical_features:
    if df[column].isnull().any():
        df[column] = df[column].fillna(
            df[column].mode()[0]
        )


missing_after = df[
    categorical_features + numerical_features
].isnull().sum().sum()

print("Missing values after handling:", missing_after)


# ============================================================
# 7. PREPARE DATA FOR K-PROTOTYPES
# ============================================================

print("\nPreparing data for K-Prototypes...")


# K-Prototypes works with:
#
# [numerical columns + categorical columns]
#
# Categorical columns must be represented as strings.

X_numeric = df[numerical_features].copy()

X_categorical = df[categorical_features].copy()

for column in categorical_features:
    X_categorical[column] = X_categorical[column].astype(str)


# ------------------------------------------------------------
# Standardize numerical variables
# ------------------------------------------------------------
#
# This prevents large-scale variables such as total_spend
# from dominating the clustering process.

scaler = StandardScaler()

X_numeric_scaled = scaler.fit_transform(X_numeric)


# Convert back to DataFrame
X_numeric_scaled = pd.DataFrame(
    X_numeric_scaled,
    columns=numerical_features,
    index=df.index
)


# Combine numerical + categorical data
X = pd.concat(
    [
        X_numeric_scaled.reset_index(drop=True),
        X_categorical.reset_index(drop=True)
    ],
    axis=1
)


# K-Prototypes needs the positions of categorical columns.
categorical_indices = [
    len(numerical_features) + i
    for i in range(len(categorical_features))
]


print("\nTotal features used:", X.shape[1])

print(
    "Number of numerical features:",
    len(numerical_features)
)

print(
    "Number of categorical features:",
    len(categorical_features)
)

print(
    "Categorical feature indices:",
    categorical_indices
)


# ============================================================
# 8. EVALUATE DIFFERENT VALUES OF K
# ============================================================

print("\n" + "=" * 70)
print("EVALUATING DIFFERENT CLUSTER COUNTS")
print("=" * 70)

evaluation_results = []


for k in K_VALUES:

    print("\n" + "-" * 60)
    print(f"Testing K = {k}")
    print("-" * 60)

    try:

        kproto = KPrototypes(
            n_clusters=k,
            init="Cao",
            n_init=3,
            max_iter=100,
            random_state=RANDOM_STATE,
            verbose=0
        )

        clusters = kproto.fit_predict(
            X.values,
            categorical=categorical_indices
        )

        cost = kproto.cost_

        # Cluster sizes
        cluster_counts = pd.Series(clusters).value_counts()

        smallest_cluster = cluster_counts.min()
        largest_cluster = cluster_counts.max()

        evaluation_results.append(
            {
                "K": k,
                "Cost": cost,
                "Smallest_Cluster_Size": smallest_cluster,
                "Largest_Cluster_Size": largest_cluster
            }
        )

        print("K:", k)
        print("Cost:", round(cost, 4))

        print("Cluster sizes:")
        print(
            cluster_counts
            .sort_index()
            .to_dict()
        )

    except Exception as e:

        print(
            f"Error while testing K={k}: {e}"
        )


# ============================================================
# 9. SAVE K EVALUATION RESULTS
# ============================================================

evaluation_df = pd.DataFrame(
    evaluation_results
)

evaluation_df.to_csv(
    EVALUATION_OUTPUT,
    index=False
)

print("\n" + "-" * 70)
print("K-PROTOTYPES EVALUATION RESULTS")
print("-" * 70)

print(evaluation_df.to_string(index=False))

print(
    "\nSaved:",
    EVALUATION_OUTPUT
)


# ============================================================
# 10. SELECT FINAL K
# ============================================================

print("\n" + "=" * 70)
print("SELECTING FINAL NUMBER OF CLUSTERS")
print("=" * 70)

print(
    f"\nUsing K = {FINAL_K} "
    "for the final segmentation."
)

print(
    "Selection is based on practical interpretability "
    "and balanced customer segmentation."
)

print(
    "The final K should not be interpreted as "
    "a mathematically proven global optimum."
)


# ============================================================
# 11. TRAIN FINAL K-PROTOTYPES MODEL
# ============================================================

print("\n" + "=" * 70)
print("TRAINING FINAL K-PROTOTYPES MODEL")
print("=" * 70)

final_kproto = KPrototypes(
    n_clusters=FINAL_K,
    init="Cao",
    n_init=5,
    max_iter=150,
    random_state=RANDOM_STATE,
    verbose=0
)


final_clusters = final_kproto.fit_predict(
    X.values,
    categorical=categorical_indices
)


print("\nFinal K-Prototypes cost:")
print(round(final_kproto.cost_, 4))


# ============================================================
# 12. ADD CLUSTER LABELS
# ============================================================

df["Cluster"] = final_clusters


# Make cluster numbering easier to read.
df["Cluster"] = df["Cluster"].astype(int)


print("\nCluster distribution:")

cluster_distribution = (
    df["Cluster"]
    .value_counts()
    .sort_index()
)

print(cluster_distribution)


print("\nCluster percentages:")

cluster_percentages = (
    df["Cluster"]
    .value_counts(normalize=True)
    .sort_index()
    * 100
)

for cluster, percentage in cluster_percentages.items():

    print(
        f"Cluster {cluster}: "
        f"{percentage:.2f}%"
    )


# ============================================================
# 13. CREATE CLUSTER PROFILES
# ============================================================

print("\n" + "=" * 70)
print("CREATING CUSTOMER SEGMENT PROFILES")
print("=" * 70)


profile_features = [
    "total_transactions",
    "total_spend",
    "total_logins",
    "total_complaints",
    "average_balance",
    "Complaint_Rate",
    "Tenure_Days"
]


cluster_profiles = (
    df.groupby("Cluster")[profile_features]
    .mean()
    .reset_index()
)


# Add customer count
cluster_counts = (
    df.groupby("Cluster")["Customer_ID"]
    .count()
    .reset_index(name="Customer_Count")
)


cluster_profiles = cluster_profiles.merge(
    cluster_counts,
    on="Cluster",
    how="left"
)


cluster_profiles["Customer_Percentage"] = (
    cluster_profiles["Customer_Count"]
    / len(df)
    * 100
)


# ============================================================
# 14. CREATE NORMALIZED PROFILE SCORE
# ============================================================

# These variables are used only to help describe clusters.
#
# They are NOT used to train the K-Prototypes model.

profile_score_columns = [
    "total_spend",
    "total_transactions",
    "total_logins",
    "average_balance"
]


for column in profile_score_columns:

    minimum = cluster_profiles[column].min()
    maximum = cluster_profiles[column].max()

    if maximum == minimum:

        cluster_profiles[
            column + "_Normalized"
        ] = 0.5

    else:

        cluster_profiles[
            column + "_Normalized"
        ] = (
            cluster_profiles[column] - minimum
        ) / (
            maximum - minimum
        )


cluster_profiles["Profile_Score"] = (
    cluster_profiles["total_spend_Normalized"]
    + cluster_profiles["total_transactions_Normalized"]
    + cluster_profiles["total_logins_Normalized"]
    + cluster_profiles["average_balance_Normalized"]
) / 4


# ============================================================
# 15. ASSIGN INTERPRETABLE SEGMENT NAMES
# ============================================================

# Rank clusters from highest to lowest profile score.

cluster_rank = (
    cluster_profiles
    .sort_values(
        "Profile_Score",
        ascending=False
    )
    ["Cluster"]
    .tolist()
)


segment_names = [
    "High Value / High Engagement",
    "Medium Value / Active",
    "Lower Value / Moderate Activity",
    "Low Value / Low Activity"
]


# If FINAL_K changes, generate generic names safely.
if FINAL_K == 4:

    cluster_name_mapping = {
        cluster: segment_names[index]
        for index, cluster
        in enumerate(cluster_rank)
    }

else:

    cluster_name_mapping = {}

    for index, cluster in enumerate(cluster_rank):

        cluster_name_mapping[
            cluster
        ] = f"Customer Segment {index + 1}"


df["Customer_Segment"] = (
    df["Cluster"]
    .map(cluster_name_mapping)
)


cluster_profiles["Customer_Segment"] = (
    cluster_profiles["Cluster"]
    .map(cluster_name_mapping)
)


# ============================================================
# 16. SORT PROFILE COLUMNS
# ============================================================

profile_columns = [
    "Cluster",
    "Customer_Segment",
    "Customer_Count",
    "Customer_Percentage",

    "total_transactions",
    "total_spend",
    "total_logins",
    "total_complaints",

    "average_balance",
    "Complaint_Rate",
    "Tenure_Days",

    "Profile_Score"
]


cluster_profiles = cluster_profiles[
    profile_columns
]


# ============================================================
# 17. SAVE CUSTOMER SEGMENTS
# ============================================================

# Keep the original customer features plus segmentation.

output_columns = [
    "Customer_ID",
    "Account_Type",
    "Cluster",
    "Customer_Segment"
] + [
    column
    for column in df.columns
    if column not in [
        "Customer_ID",
        "Account_Type",
        "Cluster",
        "Customer_Segment"
    ]
]


segment_output_df = df[output_columns].copy()


segment_output_df.to_csv(
    SEGMENT_OUTPUT,
    index=False
)


# ============================================================
# 18. SAVE CLUSTER PROFILES
# ============================================================

cluster_profiles.to_csv(
    PROFILE_OUTPUT,
    index=False
)


# ============================================================
# 19. DISPLAY FINAL RESULTS
# ============================================================

print("\n" + "=" * 70)
print("FINAL CUSTOMER SEGMENT DISTRIBUTION")
print("=" * 70)

final_summary = (
    df.groupby(
        ["Cluster", "Customer_Segment"]
    )
    .agg(
        Customer_Count=(
            "Customer_ID",
            "count"
        ),
        Average_Spend=(
            "total_spend",
            "mean"
        ),
        Average_Transactions=(
            "total_transactions",
            "mean"
        ),
        Average_Logins=(
            "total_logins",
            "mean"
        ),
        Average_Balance=(
            "average_balance",
            "mean"
        ),
        Average_Complaints=(
            "total_complaints",
            "mean"
        )
    )
    .reset_index()
)


final_summary["Customer_Percentage"] = (
    final_summary["Customer_Count"]
    / len(df)
    * 100
)


print(
    final_summary.to_string(
        index=False
    )
)


# ============================================================
# 20. DISPLAY PROFILE RESULTS
# ============================================================

print("\n" + "=" * 70)
print("CLUSTER PROFILES")
print("=" * 70)

print(
    cluster_profiles.to_string(
        index=False
    )
)


# ============================================================
# 21. OUTPUT FILE INFORMATION
# ============================================================

print("\n" + "=" * 70)
print("PHASE 3 COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nFiles created:")

print(
    f"1. {EVALUATION_OUTPUT}"
)

print(
    f"2. {SEGMENT_OUTPUT}"
)

print(
    f"3. {PROFILE_OUTPUT}"
)

print("\nFinal number of clusters:", FINAL_K)

print(
    "Total customers segmented:",
    df["Customer_ID"].nunique()
)

print("\nCustomer segmentation is ready for Phase 4.")


# ============================================================
# END
# ============================================================