"""
Phase 11 - Controlled Synthetic Banking Two-Model Uplift

This script evaluates a two-model uplift approach on a SYNTHETIC dataset.
The dataset contains True_Uplift as simulation ground truth, but that column
is NEVER used as a model feature.

Run:
    python src\generate_banking_uplift_synthetic.py
    python src\phase11_banking_two_model_uplift.py
"""

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "banking_customer_uplift_20000_v2.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

FEATURES = [
    "Age", "Tenure_Years", "Credit_Score", "Balance",
    "Num_Products", "Monthly_Transactions", "Online_Banking",
    "Credit_Card", "Loan"
]


def qini_curve(y, treatment, uplift):
    work = pd.DataFrame({
        "Outcome": y.to_numpy(),
        "Treatment": treatment.to_numpy(),
        "Uplift_Score": uplift
    }).sort_values("Uplift_Score", ascending=False).reset_index(drop=True)

    work["Treated_Count"] = (work["Treatment"] == 1).cumsum()
    work["Control_Count"] = (work["Treatment"] == 0).cumsum()
    work["Treated_Responders"] = (
        (work["Treatment"] == 1) & (work["Outcome"] == 1)
    ).cumsum()
    work["Control_Responders"] = (
        (work["Treatment"] == 0) & (work["Outcome"] == 1)
    ).cumsum()

    control_rate = (
        work["Control_Responders"]
        / work["Control_Count"].replace(0, np.nan)
    )

    work["Qini_Gain"] = (
        work["Treated_Responders"]
        - work["Treated_Count"] * control_rate
    ).fillna(0)

    work["Population_Fraction"] = (
        np.arange(len(work)) + 1
    ) / len(work)

    return work


def main():
    df = pd.read_csv(DATA_PATH)

    required = FEATURES + [
    "Customer_ID", "Treatment", "Outcome", "True_Uplift"
    ]

    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if df[required].isna().any().any():
        raise ValueError("Missing values detected.")

    if df.duplicated().any():
        raise ValueError("Duplicate rows detected.")

    X = df[FEATURES]
    y = df["Outcome"].astype(int)
    treatment = df["Treatment"].astype(int)

    # Stratify jointly by treatment and observed outcome.
    strata = treatment.astype(str) + "_" + y.astype(str)

    (
        X_train, X_test,
        y_train, y_test,
        t_train, t_test,
        id_train, id_test,
        true_train, true_test
    ) = train_test_split(
        X, y, treatment, df["Customer_ID"], df["True_Uplift"],
        test_size=0.20,
        random_state=42,
        stratify=strata
    )

    params = dict(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=True,
        random_state=42
    )

    treatment_model = HistGradientBoostingClassifier(**params)
    control_model = HistGradientBoostingClassifier(**params)

    treatment_model.fit(
        X_train[t_train == 1],
        y_train[t_train == 1]
    )
    control_model.fit(
        X_train[t_train == 0],
        y_train[t_train == 0]
    )

    p_treatment = treatment_model.predict_proba(X_test)[:, 1]
    p_control = control_model.predict_proba(X_test)[:, 1]
    predicted_uplift = p_treatment - p_control

    tm = t_test.to_numpy() == 1
    cm = t_test.to_numpy() == 0

    treatment_auc = roc_auc_score(
        y_test[tm], p_treatment[tm]
    )
    control_auc = roc_auc_score(
        y_test[cm], p_control[cm]
    )

    treatment_ll = log_loss(
        y_test[tm], p_treatment[tm]
    )
    control_ll = log_loss(
        y_test[cm], p_control[cm]
    )

    observed_treatment_rate = y_test[tm].mean()
    observed_control_rate = y_test[cm].mean()
    observed_uplift = (
        observed_treatment_rate - observed_control_rate
    )

    predictions = pd.DataFrame({
        "Customer_ID": id_test.to_numpy(),
        "Treatment": t_test.to_numpy(),
        "Outcome": y_test.to_numpy(),
        "True_Uplift": true_test.to_numpy(),
        "Predicted_Response_Treatment": p_treatment,
        "Predicted_Response_Control": p_control,
        "Predicted_Uplift": predicted_uplift
    })

    predictions["Uplift_Direction"] = np.where(
        predictions["Predicted_Uplift"] > 0,
        "Positive",
        "Non-Positive"
    )

    predictions.to_csv(
        RESULTS_DIR / "banking_v2_uplift_predictions.csv",
        index=False
    )

    # Top-K evaluation.
    top_rows = []

    for fraction in [0.01, 0.05, 0.10, 0.20, 0.30, 0.50, 1.00]:
        k = max(1, int(len(predictions) * fraction))
        top = predictions.nlargest(k, "Predicted_Uplift")

        top_t = top[top["Treatment"] == 1]
        top_c = top[top["Treatment"] == 0]

        observed_top_uplift = (
            top_t["Outcome"].mean() - top_c["Outcome"].mean()
        )

        top_rows.append({
            "Top_K_Percent": fraction * 100,
            "Customers_Targeted": k,
            "Average_Predicted_Uplift": top["Predicted_Uplift"].mean(),
            "Average_True_Uplift": top["True_Uplift"].mean(),
            "Observed_Treatment_Rate": top_t["Outcome"].mean(),
            "Observed_Control_Rate": top_c["Outcome"].mean(),
            "Observed_Uplift": observed_top_uplift,
            "Treatment_Count": len(top_t),
            "Control_Count": len(top_c)
        })

    top_k = pd.DataFrame(top_rows)
    top_k.to_csv(
        RESULTS_DIR / "banking_v2_uplift_top_k.csv",
        index=False
    )

    # Deciles.
    ranked = predictions.sort_values(
        "Predicted_Uplift", ascending=False
    ).reset_index(drop=True)

    ranked["Decile"] = pd.qcut(
        ranked.index, q=10, labels=False
    ) + 1

    decile_rows = []

    for decile, group in ranked.groupby("Decile"):
        gt = group[group["Treatment"] == 1]
        gc = group[group["Treatment"] == 0]

        decile_rows.append({
            "Decile": int(decile),
            "Customers": len(group),
            "Average_Predicted_Uplift": group["Predicted_Uplift"].mean(),
            "Average_True_Uplift": group["True_Uplift"].mean(),
            "Observed_Treatment_Rate": gt["Outcome"].mean(),
            "Observed_Control_Rate": gc["Outcome"].mean(),
            "Observed_Uplift": (
                gt["Outcome"].mean() - gc["Outcome"].mean()
            )
        })

    deciles = pd.DataFrame(decile_rows)
    deciles.to_csv(
        RESULTS_DIR / "banking_v2_uplift_deciles.csv",
        index=False
    )

    qini = qini_curve(y_test, t_test, predicted_uplift)
    qini.to_csv(
        RESULTS_DIR / "banking_v2_uplift_qini.csv",
        index=False
    )

    qini_area = np.trapezoid(
        qini["Qini_Gain"].to_numpy(),
        qini["Population_Fraction"].to_numpy()
    )

    # Correlation with known synthetic ground truth.
    true_uplift = predictions["True_Uplift"].to_numpy()
    uplift_corr = np.corrcoef(
        true_uplift, predicted_uplift
    )[0, 1]

    summary = pd.DataFrame([{
        "Dataset": "Controlled Synthetic Banking Uplift Dataset",
        "Rows": len(df),
        "Train_Rows": len(X_train),
        "Test_Rows": len(X_test),
        "Treatment_Count": int(treatment.sum()),
        "Control_Count": int((treatment == 0).sum()),
        "Observed_Treatment_Rate_Test": observed_treatment_rate,
        "Observed_Control_Rate_Test": observed_control_rate,
        "Observed_Uplift_Test": observed_uplift,
        "Mean_True_Uplift_Test": true_uplift.mean(),
        "Treatment_Model_ROC_AUC": treatment_auc,
        "Control_Model_ROC_AUC": control_auc,
        "Treatment_Model_LogLoss": treatment_ll,
        "Control_Model_LogLoss": control_ll,
        "Mean_Predicted_Uplift": predicted_uplift.mean(),
        "Predicted_Uplift_True_Uplift_Correlation": uplift_corr,
        "Positive_Predicted_Uplift_Count": int((predicted_uplift > 0).sum()),
        "Qini_Area": qini_area
    }])

    summary.to_csv(
        RESULTS_DIR / "banking_v2_uplift_summary.csv",
        index=False
    )

    print("=" * 70)
    print("PHASE 11 - CONTROLLED SYNTHETIC BANKING UPLIFT")
    print("=" * 70)
    print(f"Rows: {len(df):,}")
    print(f"Treatment: {(treatment == 1).sum():,}")
    print(f"Control: {(treatment == 0).sum():,}")
    print()
    print(f"Treatment model ROC-AUC : {treatment_auc:.4f}")
    print(f"Control model ROC-AUC   : {control_auc:.4f}")
    print(f"Observed treatment rate : {observed_treatment_rate:.4%}")
    print(f"Observed control rate   : {observed_control_rate:.4%}")
    print(f"Observed uplift         : {observed_uplift:.4%}")
    print(f"Mean true uplift        : {true_uplift.mean():.4%}")
    print(f"Mean predicted uplift   : {predicted_uplift.mean():.4%}")
    print(f"Uplift/true correlation : {uplift_corr:.4f}")
    print(f"Qini area               : {qini_area:.4f}")
    print()
    print("Top-K:")
    print(top_k.to_string(index=False))
    print()
    print("Deciles:")
    print(deciles.to_string(index=False))
    print()
    print(f"Results saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
