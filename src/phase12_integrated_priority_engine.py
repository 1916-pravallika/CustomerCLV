"""
PHASE 12 - INTEGRATED RISK + VALUE + UPLIFT FRAMEWORK

Purpose
-------
Builds:
1. Main 10,000-customer Risk + Future Value priority analysis.
2. Separate synthetic 20,000-customer Risk + Value + Uplift demonstration.

IMPORTANT:
- The 20,000 synthetic uplift customers are NOT matched to the 10,000 main customers.
- No uplift score is randomly assigned to the main customer dataset.
- True_Uplift is used only for evaluation of the synthetic uplift experiment,
  never as an input to the priority score.
"""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def minmax(series):
    lo = series.min()
    hi = series.max()
    if hi == lo:
        return pd.Series(0.5, index=series.index)
    return (series - lo) / (hi - lo)


def load_main_customer_priority():
    risk_path = RESULTS / "hgb_customer_risk_scores.csv"
    value_path = RESULTS / "hgb_customer_future_value.csv"
    segment_path = RESULTS / "customer_segments.csv"

    risk = pd.read_csv(risk_path)
    value = pd.read_csv(value_path)
    segments = pd.read_csv(segment_path)

    # Identify risk column robustly.
    risk_candidates = [
        c for c in risk.columns
        if "risk" in c.lower() and c.lower() not in {"retention_risk"}
    ]
    if not risk_candidates:
        raise ValueError(f"Could not identify continuous risk column in {risk.columns.tolist()}")

    risk_col = risk_candidates[0]

    # Identify future value column robustly.
    value_candidates = [
        c for c in value.columns
        if c != "Customer_ID" and (
            "predicted" in c.lower()
            or "future" in c.lower()
            or "value" in c.lower()
        )
    ]
    if not value_candidates:
        raise ValueError(f"Could not identify future value column in {value.columns.tolist()}")

    value_col = value_candidates[0]

    main = risk[["Customer_ID", risk_col]].merge(
        value[["Customer_ID", value_col]],
        on="Customer_ID",
        how="inner"
    )

    if "Customer_Segment" in segments.columns:
        main = main.merge(
            segments[["Customer_ID", "Customer_Segment"]],
            on="Customer_ID",
            how="left"
        )

    main = main.rename(columns={
        risk_col: "Retention_Risk_Score",
        value_col: "Predicted_Future_Value"
    })

    main["Risk_Normalized"] = minmax(main["Retention_Risk_Score"])
    main["Value_Normalized"] = minmax(main["Predicted_Future_Value"])

    # Equal-weight integrated risk + value score, matching the existing framework.
    main["Risk_Value_Score"] = (
        0.50 * main["Risk_Normalized"]
        + 0.50 * main["Value_Normalized"]
    )

    main["Risk_Value_Priority"] = pd.qcut(
        main["Risk_Value_Score"],
        q=[0, 0.67, 0.90, 1.0],
        labels=["Lower", "Medium", "High"],
        duplicates="drop"
    )

    main["Risk_Group"] = np.where(
        main["Retention_Risk_Score"] >= main["Retention_Risk_Score"].median(),
        "High Risk",
        "Lower Risk"
    )
    main["Value_Group"] = np.where(
        main["Predicted_Future_Value"] >= main["Predicted_Future_Value"].median(),
        "High Value",
        "Lower Value"
    )

    main["Risk_Value_Matrix"] = (
        main["Risk_Group"] + " - " + main["Value_Group"]
    )

    main.to_csv(
        RESULTS / "phase12_main_risk_value_priority.csv",
        index=False
    )

    summary = (
        main.groupby("Risk_Value_Priority", observed=False)
        .agg(
            Customers=("Customer_ID", "count"),
            Average_Risk=("Retention_Risk_Score", "mean"),
            Average_Future_Value=("Predicted_Future_Value", "mean"),
            Average_Priority_Score=("Risk_Value_Score", "mean")
        )
        .reset_index()
    )

    summary.to_csv(
        RESULTS / "phase12_main_risk_value_summary.csv",
        index=False
    )

    matrix = (
        main.groupby("Risk_Value_Matrix")
        .agg(
            Customers=("Customer_ID", "count"),
            Average_Risk=("Retention_Risk_Score", "mean"),
            Average_Future_Value=("Predicted_Future_Value", "mean"),
            Average_Priority_Score=("Risk_Value_Score", "mean")
        )
        .reset_index()
    )

    matrix.to_csv(
        RESULTS / "phase12_main_risk_value_matrix.csv",
        index=False
    )

    return main


def build_synthetic_three_way_demo():
    path = RESULTS / "banking_v2_uplift_predictions.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run Phase 11 first."
        )

    uplift = pd.read_csv(path)

    required = {
        "Customer_ID",
        "Predicted_Uplift",
        "True_Uplift"
    }
    missing = required - set(uplift.columns)

    if missing:
        raise ValueError(
            f"Missing columns in Phase 11 predictions: {sorted(missing)}"
        )

    # Synthetic demonstration only.
    # We construct a transparent risk/value layer from the same synthetic
    # customer characteristics available in the generated dataset.
    data_path = ROOT / "data" / "banking_customer_uplift_20000_v2.csv"
    data = pd.read_csv(data_path)
    demo = data.merge(
        uplift[["Customer_ID", "Predicted_Uplift"]],
        on="Customer_ID",
        how="inner"
    )

    # Synthetic proxy layers for demonstration:
    # higher transaction activity, balance and products represent greater
    # relative customer value; lower engagement represents greater risk.
    demo["Relative_Value_Raw"] = (
        0.35 * minmax(demo["Balance"])
        + 0.30 * minmax(demo["Monthly_Transactions"])
        + 0.20 * minmax(demo["Num_Products"])
        + 0.15 * minmax(demo["Credit_Score"])
    )

    demo["Risk_Raw"] = (
        0.50 * (1 - minmax(demo["Monthly_Transactions"]))
        + 0.25 * (1 - minmax(demo["Credit_Score"]))
        + 0.25 * (1 - minmax(demo["Num_Products"]))
    )

    demo["Risk_Normalized"] = minmax(demo["Risk_Raw"])
    demo["Value_Normalized"] = minmax(demo["Relative_Value_Raw"])
    demo["Uplift_Normalized"] = minmax(demo["Predicted_Uplift"])

    # Demonstration weights. These are not claimed to be optimal.
    # They provide a transparent starting point for the three-way framework.
    demo["Integrated_Three_Way_Score"] = (
        0.40 * demo["Risk_Normalized"]
        + 0.35 * demo["Value_Normalized"]
        + 0.25 * demo["Uplift_Normalized"]
    )

    demo["Priority"] = pd.qcut(
        demo["Integrated_Three_Way_Score"],
        q=[0, 0.67, 0.90, 1.0],
        labels=["Lower", "Medium", "High"],
        duplicates="drop"
    )

    demo["Risk_Group"] = np.where(
        demo["Risk_Raw"] >= demo["Risk_Raw"].median(),
        "High Risk",
        "Lower Risk"
    )

    demo["Value_Group"] = np.where(
        demo["Relative_Value_Raw"] >= demo["Relative_Value_Raw"].median(),
        "High Value",
        "Lower Value"
    )

    demo["Uplift_Group"] = np.where(
        demo["Predicted_Uplift"] >= demo["Predicted_Uplift"].median(),
        "Higher Uplift",
        "Lower Uplift"
    )

    demo["Three_Way_Group"] = (
        demo["Risk_Group"] + " | "
        + demo["Value_Group"] + " | "
        + demo["Uplift_Group"]
    )

    # Compare predicted uplift with true simulation uplift.
    demo["Uplift_Absolute_Error"] = (
        demo["Predicted_Uplift"] - demo["True_Uplift"]
    ).abs()

    demo.to_csv(
        RESULTS / "phase12_synthetic_three_way_priority.csv",
        index=False
    )

    priority_summary = (
        demo.groupby("Priority", observed=False)
        .agg(
            Customers=("Customer_ID", "count"),
            Average_Risk=("Risk_Normalized", "mean"),
            Average_Value=("Value_Normalized", "mean"),
            Average_Predicted_Uplift=("Predicted_Uplift", "mean"),
            Average_True_Uplift=("True_Uplift", "mean"),
            Average_Integrated_Score=("Integrated_Three_Way_Score", "mean")
        )
        .reset_index()
    )

    priority_summary.to_csv(
        RESULTS / "phase12_synthetic_three_way_summary.csv",
        index=False
    )

    group_summary = (
        demo.groupby("Three_Way_Group")
        .agg(
            Customers=("Customer_ID", "count"),
            Average_Risk=("Risk_Normalized", "mean"),
            Average_Value=("Value_Normalized", "mean"),
            Average_Predicted_Uplift=("Predicted_Uplift", "mean"),
            Average_True_Uplift=("True_Uplift", "mean"),
            Average_Integrated_Score=("Integrated_Three_Way_Score", "mean")
        )
        .reset_index()
        .sort_values("Average_Integrated_Score", ascending=False)
    )

    group_summary.to_csv(
        RESULTS / "phase12_synthetic_three_way_groups.csv",
        index=False
    )

    # Top-K comparison for the three-way score.
    top_rows = []

    for fraction in [0.01, 0.05, 0.10, 0.20]:
        k = max(1, int(len(demo) * fraction))
        top = demo.nlargest(k, "Integrated_Three_Way_Score")

        top_rows.append({
            "Top_K_Percent": fraction * 100,
            "Customers": k,
            "Average_Risk": top["Risk_Normalized"].mean(),
            "Average_Value": top["Value_Normalized"].mean(),
            "Average_Predicted_Uplift": top["Predicted_Uplift"].mean(),
            "Average_True_Uplift": top["True_Uplift"].mean(),
            "Average_Integrated_Score": top["Integrated_Three_Way_Score"].mean()
        })

    top_k = pd.DataFrame(top_rows)
    top_k.to_csv(
        RESULTS / "phase12_synthetic_three_way_top_k.csv",
        index=False
    )

    return demo, priority_summary, group_summary, top_k


def main():
    print("=" * 78)
    print("PHASE 12 - INTEGRATED RISK + VALUE + UPLIFT FRAMEWORK")
    print("=" * 78)

    print("\n[1/2] Main 10,000-customer Risk + Future Value analysis...")
    main = load_main_customer_priority()

    print(f"Main customers integrated: {len(main):,}")

    print("\n[2/2] Synthetic 20,000-customer Risk + Value + Uplift demonstration...")
    demo, priority_summary, group_summary, top_k = build_synthetic_three_way_demo()

    print(f"Synthetic customers evaluated: {len(demo):,}")

    print("\n--- MAIN DATASET: RISK + VALUE ---")
    print(
        main["Risk_Value_Priority"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\n--- SYNTHETIC DATASET: THREE-WAY PRIORITY ---")
    print(
        priority_summary.to_string(index=False)
    )

    print("\n--- SYNTHETIC THREE-WAY TOP-K ---")
    print(
        top_k.to_string(index=False)
    )

    print("\n--- SYNTHETIC THREE-WAY GROUPS ---")
    print(
        group_summary.head(10).to_string(index=False)
    )

    print("\nOutputs saved to:")
    print(RESULTS)


if __name__ == "__main__":
    main()
