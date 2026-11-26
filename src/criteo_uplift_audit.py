import pandas as pd
import numpy as np
import os

# --------------------------------------------------
# 1. Load data
# --------------------------------------------------

DATA_PATH = "data/criteo_uplift.csv"
RESULTS_DIR = "results"

os.makedirs(RESULTS_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("CRITEO UPLIFT DATASET AUDIT")
print("=" * 60)

# --------------------------------------------------
# 2. Basic information
# --------------------------------------------------

print("\nDataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

# --------------------------------------------------
# 3. Missing values
# --------------------------------------------------

print("\nMissing Values:")
print(df.isnull().sum())

# --------------------------------------------------
# 4. Duplicate rows
# --------------------------------------------------

duplicates = df.duplicated().sum()

print("\nDuplicate Rows:")
print(duplicates)

# --------------------------------------------------
# 5. Treatment distribution
# --------------------------------------------------

print("\nTreatment Distribution:")
print(df["treatment"].value_counts())

print("\nTreatment Proportion:")
print(df["treatment"].value_counts(normalize=True))

# --------------------------------------------------
# 6. Outcome distributions
# --------------------------------------------------

print("\nConversion Distribution:")
print(df["conversion"].value_counts())

print("\nVisit Distribution:")
print(df["visit"].value_counts())

print("\nExposure Distribution:")
print(df["exposure"].value_counts())

# --------------------------------------------------
# 7. Treatment vs outcome
# --------------------------------------------------

print("\nTreatment vs Conversion:")

conversion_table = pd.crosstab(
    df["treatment"],
    df["conversion"]
)

print(conversion_table)

print("\nConversion Rate by Treatment:")

conversion_rate = (
    df.groupby("treatment")["conversion"]
    .mean()
)

print(conversion_rate)

# --------------------------------------------------
# 8. Visit rate
# --------------------------------------------------

print("\nVisit Rate by Treatment:")

visit_rate = (
    df.groupby("treatment")["visit"]
    .mean()
)

print(visit_rate)

# --------------------------------------------------
# 9. Exposure rate
# --------------------------------------------------

print("\nExposure Rate by Treatment:")

exposure_rate = (
    df.groupby("treatment")["exposure"]
    .mean()
)

print(exposure_rate)

# --------------------------------------------------
# 10. Observed conversion uplift
# --------------------------------------------------

if 0 in conversion_rate.index and 1 in conversion_rate.index:

    control_conversion = conversion_rate.loc[0]
    treatment_conversion = conversion_rate.loc[1]

    absolute_uplift = treatment_conversion - control_conversion

    relative_uplift = (
        (treatment_conversion - control_conversion)
        / control_conversion
        if control_conversion > 0
        else np.nan
    )

    print("\nObserved Conversion Uplift:")
    print(
        f"Control conversion rate   : {control_conversion:.6f}"
    )

    print(
        f"Treatment conversion rate : {treatment_conversion:.6f}"
    )

    print(
        f"Absolute uplift            : {absolute_uplift:.6f}"
    )

    print(
        f"Relative uplift            : {relative_uplift:.2%}"
    )

else:

    print("\nWARNING:")
    print("Both treatment and control groups are not present.")

# --------------------------------------------------
# 11. Feature summary
# --------------------------------------------------

feature_columns = [
    f"f{i}" for i in range(12)
]

print("\nFeature Summary:")

print(
    df[feature_columns].describe().T
)

# --------------------------------------------------
# 12. Treatment balance
# --------------------------------------------------

print("\nTreatment Balance by Feature:")

balance_rows = []

for feature in feature_columns:

    control_mean = df.loc[
        df["treatment"] == 0,
        feature
    ].mean()

    treatment_mean = df.loc[
        df["treatment"] == 1,
        feature
    ].mean()

    balance_rows.append({
        "Feature": feature,
        "Control_Mean": control_mean,
        "Treatment_Mean": treatment_mean,
        "Difference": treatment_mean - control_mean
    })

balance_df = pd.DataFrame(balance_rows)

print(balance_df)

# --------------------------------------------------
# 13. Save audit results
# --------------------------------------------------

audit_summary = pd.DataFrame({
    "Metric": [
        "Rows",
        "Columns",
        "Missing Values",
        "Duplicate Rows",
        "Control Count",
        "Treatment Count",
        "Control Conversion Rate",
        "Treatment Conversion Rate",
        "Control Visit Rate",
        "Treatment Visit Rate",
        "Control Exposure Rate",
        "Treatment Exposure Rate"
    ],
    "Value": [
        len(df),
        len(df.columns),
        df.isnull().sum().sum(),
        duplicates,
        (df["treatment"] == 0).sum(),
        (df["treatment"] == 1).sum(),
        conversion_rate.get(0, np.nan),
        conversion_rate.get(1, np.nan),
        visit_rate.get(0, np.nan),
        visit_rate.get(1, np.nan),
        exposure_rate.get(0, np.nan),
        exposure_rate.get(1, np.nan)
    ]
})

audit_summary.to_csv(
    f"{RESULTS_DIR}/criteo_uplift_audit_summary.csv",
    index=False
)

balance_df.to_csv(
    f"{RESULTS_DIR}/criteo_treatment_balance.csv",
    index=False
)

print("\n" + "=" * 60)
print("AUDIT COMPLETED")
print("=" * 60)

print("\nFiles saved:")
print("results/criteo_uplift_audit_summary.csv")
print("results/criteo_treatment_balance.csv")