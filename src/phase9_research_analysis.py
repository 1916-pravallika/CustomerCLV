import pandas as pd
from pathlib import Path

print("=" * 70)
print("PHASE 9 - RESEARCH ANALYSIS")
print("=" * 70)

RESULTS_DIR = Path("results")


# ==============================================================
# RESEARCH QUESTION
# ==============================================================

research_question = (
    "Can integrating retention-risk probability, relative customer "
    "value, and treatment-response information provide a more "
    "comprehensive framework for retention-targeting decisions than "
    "using a single customer measure?"
)

print("\nRESEARCH QUESTION")
print("-" * 70)
print(research_question)


# ==============================================================
# 1. CUSTOMER SEGMENTATION
# ==============================================================

print("\n" + "=" * 70)
print("1. CUSTOMER SEGMENTATION ANALYSIS")
print("=" * 70)

segment_file = RESULTS_DIR / "customer_segment_profiles.csv"

segments = pd.read_csv(segment_file)

print(segments.to_string(index=False))

largest_segment = segments.loc[
    segments["Customer_Count"].idxmax()
]

highest_profile = segments.loc[
    segments["Profile_Score"].idxmax()
]

print("\nKey observations:")
print(
    f"- The largest segment is '{largest_segment['Customer_Segment']}' "
    f"with {int(largest_segment['Customer_Count'])} customers "
    f"({largest_segment['Customer_Percentage']:.2f}%)."
)

print(
    f"- The highest profile score is associated with "
    f"'{highest_profile['Customer_Segment']}'."
)

print(
    "- K-Prototypes provides a behavioral segmentation layer that "
    "allows customers to be examined beyond a single risk or value "
    "measure."
)


# ==============================================================
# 2. RETENTION RISK ANALYSIS
# ==============================================================

print("\n" + "=" * 70)
print("2. RETENTION RISK ANALYSIS")
print("=" * 70)

retention_file = (
    RESULTS_DIR /
    "retention_model_comparison_with_hgb.csv"
)

retention = pd.read_csv(retention_file)

print(retention.to_string(index=False))

best_roc = retention.loc[
    retention["ROC_AUC"].idxmax()
]

best_pr = retention.loc[
    retention["PR_AUC"].idxmax()
]

print("\nKey observations:")

print(
    f"- Highest ROC-AUC: {best_roc['Model']} "
    f"({best_roc['ROC_AUC']:.4f})."
)

print(
    f"- Highest PR-AUC: {best_pr['Model']} "
    f"({best_pr['PR_AUC']:.4f})."
)

print(
    "- The Histogram Gradient Boosting Classifier is retained because "
    "it is the retention-risk model specified in the proposed "
    "architecture."
)

print(
    "- Comparative evaluation shows that the HGB model should not be "
    "described as universally superior to the baseline models."
)


# ==============================================================
# 3. FUTURE VALUE ANALYSIS
# ==============================================================

print("\n" + "=" * 70)
print("3. FUTURE VALUE ANALYSIS")
print("=" * 70)

value_file = RESULTS_DIR / "hgb_future_value_model_results.csv"

value_results = pd.read_csv(value_file)

print(value_results.to_string(index=False))

hgb_value = value_results[
    value_results["Model"]
    == "Histogram Gradient Boosting Regressor"
].iloc[0]

baseline_value = value_results[
    value_results["Model"]
    == "Mean Baseline"
].iloc[0]

print("\nKey observations:")

if hgb_value["RMSE"] < baseline_value["RMSE"]:
    rmse_statement = "lower"
else:
    rmse_statement = "higher"

if hgb_value["MAE"] < baseline_value["MAE"]:
    mae_statement = "lower"
else:
    mae_statement = "higher"

print(
    f"- HGB RMSE is {rmse_statement} than the mean baseline."
)

print(
    f"- HGB MAE is {mae_statement} than the mean baseline."
)

print(
    f"- HGB R² = {hgb_value['R2']:.4f}."
)

print(
    "- The near-zero/negative R² indicates that exact future spending "
    "is weakly predictable using the available features."
)

print(
    "- The output should therefore be described as predicted future "
    "value rather than traditional Customer Lifetime Value (CLV)."
)


# ==============================================================
# 4. UPLIFT ANALYSIS
# ==============================================================

print("\n" + "=" * 70)
print("4. TWO-MODEL UPLIFT ANALYSIS")
print("=" * 70)

uplift_model_file = (
    RESULTS_DIR /
    "criteo_two_model_model_results.csv"
)

uplift_topk_file = (
    RESULTS_DIR /
    "criteo_two_model_top_k.csv"
)

uplift_models = pd.read_csv(uplift_model_file)
uplift_topk = pd.read_csv(uplift_topk_file)

print("\nUplift model results:")
print(uplift_models.to_string(index=False))

print("\nTop-K results:")
print(uplift_topk.to_string(index=False))

best_uplift = uplift_topk.loc[
    uplift_topk["Observed_Uplift"].idxmax()
]

print("\nKey observations:")

print(
    f"- The highest observed uplift among the evaluated top-K groups "
    f"occurred at Top {best_uplift['Top_K_Percentage']:.0f}%."
)

print(
    f"- Observed uplift for that group was "
    f"{best_uplift['Observed_Uplift']:.6f}."
)

print(
    "- The uplift experiment demonstrates heterogeneity in estimated "
    "treatment response."
)

print(
    "- The uplift model is evaluated on the Criteo experimental "
    "dataset and is not transferred to individual banking customers."
)


# ==============================================================
# 5. INTEGRATED PRIORITY ANALYSIS
# ==============================================================

print("\n" + "=" * 70)
print("5. INTEGRATED PRIORITY ANALYSIS")
print("=" * 70)

strategy_file = RESULTS_DIR / "strategy_comparison.csv"
matrix_file = RESULTS_DIR / "priority_matrix.csv"

strategy = pd.read_csv(strategy_file)
matrix = pd.read_csv(matrix_file)

print("\nStrategy comparison:")
print(strategy.to_string(index=False))

print("\nPriority matrix:")
print(matrix.to_string(index=False))

high_risk_high_value = matrix[
    matrix["Priority_Matrix"]
    == "High Risk - High Value"
].iloc[0]

print("\nKey observations:")

print(
    f"- {int(high_risk_high_value['Customer_Count'])} customers "
    f"({high_risk_high_value['Customer_Percentage']:.2f}%) are "
    "classified as High Risk - High Value."
)

print(
    "- Risk-only selection emphasizes customers with higher estimated "
    "retention risk."
)

print(
    "- Value-only selection emphasizes customers with higher predicted "
    "future value."
)

print(
    "- Risk + Value combines the two dimensions and therefore identifies "
    "customers based on both estimated retention risk and predicted "
    "future value."
)

print(
    "- The results demonstrate complementarity between risk and value "
    "dimensions rather than establishing that one strategy is "
    "universally superior."
)


# ==============================================================
# 6. RESEARCH QUESTION ANALYSIS
# ==============================================================

print("\n" + "=" * 70)
print("6. RESEARCH QUESTION ANALYSIS")
print("=" * 70)

research_analysis = """

The analysis provides evidence that retention risk and customer value
represent complementary dimensions for customer prioritization.

The retention-risk component identifies customers according to their
estimated likelihood of future behavioral deterioration.

The predicted-future-value component provides a second dimension for
distinguishing customers according to expected future spending.

Combining these dimensions produces a four-group priority matrix:
High Risk - High Value, High Risk - Lower Value, Lower Risk - High
Value, and Lower Risk - Lower Value.

This provides a broader decision framework than using only one
customer measure because the same customer can have high estimated
risk but relatively low predicted value, or relatively high predicted
value but lower estimated risk.

The K-Prototypes segmentation adds another behavioral perspective by
grouping customers according to numerical behavioral features and
account type.

The Criteo two-model uplift experiment provides evidence that
treatment response can vary across customers and that uplift-based
ranking can identify groups with different observed treatment-control
differences.

However, the banking dataset does not contain randomized treatment and
control outcomes. Therefore, individual Criteo uplift predictions
cannot be assigned to banking customers, and the causal incremental
effect of treatment targeting cannot be established for the banking
population.

Therefore, the current study supports an integrated risk-and-value
prioritization framework for the banking data, while treatment-response
modeling is demonstrated separately using the Criteo experimental
dataset.
"""

print(research_analysis)


# ==============================================================
# 7. LIMITATIONS
# ==============================================================

print("\n" + "=" * 70)
print("7. STUDY LIMITATIONS")
print("=" * 70)

limitations = [
    "The banking dataset does not contain an explicit observed churn label.",
    "The retention target is a future behavioral risk proxy based on transaction change.",
    "Exact future spending is difficult to predict with the available historical features.",
    "The future-value model performs close to the mean baseline.",
    "The banking dataset does not contain randomized treatment/control outcomes.",
    "Individual-level Criteo uplift scores cannot be transferred to banking customers.",
    "Causal retention improvement cannot be established from the current banking data.",
    "The K-Prototypes K=4 solution is a practical and interpretable segmentation choice, not a proof of globally optimal clustering."
]

for i, limitation in enumerate(limitations, 1):
    print(f"{i}. {limitation}")


# ==============================================================
# 8. FINAL RESEARCH CONCLUSION
# ==============================================================

print("\n" + "=" * 70)
print("8. RESEARCH CONCLUSION")
print("=" * 70)

conclusion = """

The project demonstrates a multi-dimensional customer prioritization
framework that combines behavioral segmentation, retention-risk
estimation, predicted future value, and an externally evaluated
treatment-response component.

For the banking dataset, the integrated priority engine successfully
combines retention risk and predicted future value into customer-level
priority groups.

The results show that risk-only and value-only approaches emphasize
different customer characteristics, while the integrated approach
captures both dimensions.

The Criteo experiment additionally demonstrates that treatment response
can vary across customers and can be evaluated using a two-model uplift
framework.

However, because randomized treatment outcomes are unavailable for the
banking customers, the current study does not establish a causal
incremental benefit from adding individual-level uplift predictions to
the banking prioritization system.

Overall, the findings support the use of an integrated risk-and-value
framework for retention prioritization, with uplift modeling serving as
a separate experimental component until suitable treatment-response
data becomes available for the target customer population.
"""

print(conclusion)


# ==============================================================
# 9. SAVE RESEARCH ANALYSIS
# ==============================================================

analysis_text = f"""
CUSTOMER RETENTION ANALYTICS
PHASE 9 - RESEARCH ANALYSIS

RESEARCH QUESTION
{research_question}

============================================================
CUSTOMER SEGMENTATION
============================================================

{research_analysis}

============================================================
STUDY LIMITATIONS
============================================================

"""

for i, limitation in enumerate(limitations, 1):
    analysis_text += f"{i}. {limitation}\n"

analysis_text += """

============================================================
FINAL RESEARCH CONCLUSION
============================================================

""" + conclusion

output_file = RESULTS_DIR / "phase9_research_analysis.txt"

with open(output_file, "w", encoding="utf-8") as f:
    f.write(analysis_text)

print("\nSaved:")
print(output_file)

print("\n" + "=" * 70)
print("PHASE 9 - RESEARCH ANALYSIS COMPLETED")
print("=" * 70)