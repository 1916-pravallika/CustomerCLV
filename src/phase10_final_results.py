import pandas as pd
from pathlib import Path

print("=" * 70)
print("PHASE 10 - FINAL RESULTS CONSOLIDATION")
print("=" * 70)

RESULTS_DIR = Path("results")


# ==============================================================
# 1. LOAD ALL RESULTS
# ==============================================================

print("\nLoading project results...")

retention = pd.read_csv(
    RESULTS_DIR / "retention_model_comparison_with_hgb.csv"
)

value = pd.read_csv(
    RESULTS_DIR / "hgb_future_value_model_results.csv"
)

segments = pd.read_csv(
    RESULTS_DIR / "customer_segment_profiles.csv"
)

priority = pd.read_csv(
    RESULTS_DIR / "integrated_priority_summary.csv"
)

matrix = pd.read_csv(
    RESULTS_DIR / "priority_matrix.csv"
)

strategy = pd.read_csv(
    RESULTS_DIR / "strategy_comparison.csv"
)

uplift_models = pd.read_csv(
    RESULTS_DIR / "criteo_two_model_model_results.csv"
)

uplift_topk = pd.read_csv(
    RESULTS_DIR / "criteo_two_model_top_k.csv"
)

print("All result files loaded successfully.")


# ==============================================================
# 2. PROJECT SUMMARY
# ==============================================================

print("\n" + "=" * 70)
print("PROJECT SUMMARY")
print("=" * 70)

total_customers = 10000

high_priority = int(
    priority.loc[
        priority["Priority_Level"] == "High",
        "Customer_Count"
    ].iloc[0]
)

medium_priority = int(
    priority.loc[
        priority["Priority_Level"] == "Medium",
        "Customer_Count"
    ].iloc[0]
)

lower_priority = int(
    priority.loc[
        priority["Priority_Level"] == "Lower",
        "Customer_Count"
    ].iloc[0]
)

high_risk_high_value = int(
    matrix.loc[
        matrix["Priority_Matrix"]
        == "High Risk - High Value",
        "Customer_Count"
    ].iloc[0]
)

high_risk_high_value_pct = float(
    matrix.loc[
        matrix["Priority_Matrix"]
        == "High Risk - High Value",
        "Customer_Percentage"
    ].iloc[0]
)

print(f"Total customers: {total_customers}")
print(f"High priority: {high_priority}")
print(f"Medium priority: {medium_priority}")
print(f"Lower priority: {lower_priority}")
print(
    f"High Risk + High Value: "
    f"{high_risk_high_value} ({high_risk_high_value_pct:.2f}%)"
)


# ==============================================================
# 3. RETENTION MODEL RESULTS
# ==============================================================

print("\n" + "=" * 70)
print("RETENTION MODEL RESULTS")
print("=" * 70)

print(retention.to_string(index=False))

best_roc_model = retention.loc[
    retention["ROC_AUC"].idxmax()
]

best_pr_model = retention.loc[
    retention["PR_AUC"].idxmax()
]

hgb_row = retention[
    retention["Model"]
    == "Histogram Gradient Boosting Classifier"
].iloc[0]

print("\nBest ROC-AUC model:")
print(
    f"{best_roc_model['Model']} = "
    f"{best_roc_model['ROC_AUC']:.4f}"
)

print("\nBest PR-AUC model:")
print(
    f"{best_pr_model['Model']} = "
    f"{best_pr_model['PR_AUC']:.4f}"
)

print("\nPPT-specified HGB model:")
print(
    f"ROC-AUC = {hgb_row['ROC_AUC']:.4f}, "
    f"PR-AUC = {hgb_row['PR_AUC']:.4f}"
)


# ==============================================================
# 4. FUTURE VALUE RESULTS
# ==============================================================

print("\n" + "=" * 70)
print("FUTURE VALUE RESULTS")
print("=" * 70)

print(value.to_string(index=False))

hgb_value = value[
    value["Model"]
    == "Histogram Gradient Boosting Regressor"
].iloc[0]

baseline_value = value[
    value["Model"]
    == "Mean Baseline"
].iloc[0]

print("\nHGB Future Value:")
print(f"MAE  : {hgb_value['MAE']:.2f}")
print(f"RMSE : {hgb_value['RMSE']:.2f}")
print(f"R2   : {hgb_value['R2']:.4f}")

print("\nMean Baseline:")
print(f"MAE  : {baseline_value['MAE']:.2f}")
print(f"RMSE : {baseline_value['RMSE']:.2f}")
print(f"R2   : {baseline_value['R2']:.4f}")


# ==============================================================
# 5. SEGMENTATION RESULTS
# ==============================================================

print("\n" + "=" * 70)
print("CUSTOMER SEGMENTATION RESULTS")
print("=" * 70)

print(segments.to_string(index=False))

largest_segment = segments.loc[
    segments["Customer_Count"].idxmax()
]

print(
    f"\nLargest segment: "
    f"{largest_segment['Customer_Segment']} "
    f"({int(largest_segment['Customer_Count'])} customers)"
)


# ==============================================================
# 6. UPLIFT RESULTS
# ==============================================================

print("\n" + "=" * 70)
print("UPLIFT RESULTS")
print("=" * 70)

print(uplift_models.to_string(index=False))

print("\nTop-K uplift:")
print(uplift_topk.to_string(index=False))

best_uplift = uplift_topk.loc[
    uplift_topk["Observed_Uplift"].idxmax()
]

print(
    f"\nHighest observed uplift among tested Top-K groups: "
    f"Top {best_uplift['Top_K_Percentage']:.0f}%"
)

print(
    f"Observed uplift: "
    f"{best_uplift['Observed_Uplift']:.6f}"
)


# ==============================================================
# 7. PRIORITY MATRIX
# ==============================================================

print("\n" + "=" * 70)
print("FINAL PRIORITY MATRIX")
print("=" * 70)

print(matrix.to_string(index=False))


# ==============================================================
# 8. STRATEGY COMPARISON
# ==============================================================

print("\n" + "=" * 70)
print("FINAL STRATEGY COMPARISON")
print("=" * 70)

print(strategy.to_string(index=False))


# ==============================================================
# 9. FINAL FINDINGS
# ==============================================================

print("\n" + "=" * 70)
print("FINAL PROJECT FINDINGS")
print("=" * 70)

findings = [
    "K-Prototypes identified four interpretable customer segments.",
    
    "The HGB Classifier was implemented as the PPT-specified "
    "retention-risk model.",
    
    "Logistic Regression achieved the highest ROC-AUC among the "
    "compared retention models.",
    
    "Random Forest achieved the highest PR-AUC among the compared "
    "retention models.",
    
    "The HGB future-value model performed close to the mean baseline, "
    "indicating limited predictability of exact future spending.",
    
    "The two-model uplift experiment on the Criteo dataset demonstrated "
    "variation in treatment response across ranked customer groups.",
    
    "The banking priority engine combines retention risk and predicted "
    "future value into a customer-level priority score.",
    
    f"{high_risk_high_value} customers "
    f"({high_risk_high_value_pct:.2f}%) were classified as "
    "High Risk - High Value.",
    
    "Risk-only, value-only and risk-plus-value strategies emphasize "
    "different customer characteristics.",
    
    "Criteo uplift predictions were not assigned to banking customers "
    "because randomized treatment/control outcomes are unavailable "
    "for the banking dataset.",
    
    "The current data does not establish a causal incremental retention "
    "benefit from individual-level uplift targeting for banking customers."
]

for i, finding in enumerate(findings, 1):
    print(f"{i}. {finding}")


# ==============================================================
# 10. FINAL RESEARCH CONCLUSION
# ==============================================================

print("\n" + "=" * 70)
print("FINAL RESEARCH CONCLUSION")
print("=" * 70)

conclusion = """
The project developed and evaluated a multi-dimensional customer
prioritization framework based on behavioral segmentation,
retention-risk estimation, predicted future value and treatment-response
modeling.

For the banking dataset, the integrated priority engine combines
retention risk and predicted future value to distinguish customers
across four priority groups. This provides a broader targeting
framework than considering risk or value independently.

The retention experiments show that different models provide different
trade-offs across ROC-AUC, PR-AUC, recall and other classification
metrics. The HGB model was retained because it is the model specified
in the proposed architecture.

The future-value experiment showed that exact future spending is
difficult to predict from the available historical features, with the
HGB model performing slightly worse than the mean baseline.

The Criteo experiment demonstrates that treatment response can vary
across customers and that a two-model uplift approach can identify
groups with different observed treatment-control differences.

However, randomized treatment outcomes are unavailable for the banking
customers. Therefore, Criteo individual-level uplift scores cannot be
transferred to the banking population, and causal incremental
retention improvement cannot be established for the banking dataset.

Overall, the study supports an integrated risk-and-value framework for
customer retention prioritization while identifying uplift modeling as
an additional component that requires suitable treatment-response data
from the target customer population.
"""

print(conclusion)


# ==============================================================
# 11. SAVE FINAL SUMMARY
# ==============================================================

summary_file = RESULTS_DIR / "phase10_final_results_summary.txt"

with open(summary_file, "w", encoding="utf-8") as f:

    f.write("CUSTOMER RETENTION ANALYTICS\n")
    f.write("PHASE 10 - FINAL RESULTS SUMMARY\n")
    f.write("=" * 70 + "\n\n")

    f.write("PROJECT SUMMARY\n")
    f.write("-" * 70 + "\n")
    f.write(f"Total customers: {total_customers}\n")
    f.write(f"High priority: {high_priority}\n")
    f.write(f"Medium priority: {medium_priority}\n")
    f.write(f"Lower priority: {lower_priority}\n")
    f.write(
        f"High Risk + High Value: "
        f"{high_risk_high_value} "
        f"({high_risk_high_value_pct:.2f}%)\n\n"
    )

    f.write("FINAL FINDINGS\n")
    f.write("-" * 70 + "\n")

    for i, finding in enumerate(findings, 1):
        f.write(f"{i}. {finding}\n")

    f.write("\nFINAL RESEARCH CONCLUSION\n")
    f.write("-" * 70 + "\n")
    f.write(conclusion)

print("\nSaved:")
print(summary_file)


# ==============================================================
# 12. CREATE FINAL EXCEL WORKBOOK
# ==============================================================

excel_file = RESULTS_DIR / "final_capstone_results_v2.xlsx"

with pd.ExcelWriter(excel_file, engine="openpyxl") as writer:

    retention.to_excel(
        writer,
        sheet_name="Retention_Models",
        index=False
    )

    value.to_excel(
        writer,
        sheet_name="Future_Value",
        index=False
    )

    segments.to_excel(
        writer,
        sheet_name="Customer_Segments",
        index=False
    )

    matrix.to_excel(
        writer,
        sheet_name="Priority_Matrix",
        index=False
    )

    strategy.to_excel(
        writer,
        sheet_name="Strategy_Comparison",
        index=False
    )

    uplift_models.to_excel(
        writer,
        sheet_name="Uplift_Models",
        index=False
    )

    uplift_topk.to_excel(
        writer,
        sheet_name="Uplift_TopK",
        index=False
    )

print("Saved:")
print(excel_file)


print("\n" + "=" * 70)
print("PHASE 10 - FINAL RESULTS COMPLETED")
print("=" * 70)