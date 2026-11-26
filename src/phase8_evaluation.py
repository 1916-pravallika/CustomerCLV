import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

print("=" * 70)
print("PHASE 8 - MODEL AND INTEGRATED SYSTEM EVALUATION")
print("=" * 70)

RESULTS_DIR = Path("results")


# ==============================================================
# 1. RETENTION MODEL EVALUATION
# ==============================================================

print("\n" + "=" * 70)
print("1. RETENTION RISK MODEL EVALUATION")
print("=" * 70)

retention_file = RESULTS_DIR / "hgb_retention_model_results.csv"

if retention_file.exists():

    retention_results = pd.read_csv(retention_file)

    print("\nHGB Retention Classifier Results:")
    print(retention_results.to_string(index=False))

else:
    print("HGB retention results file not found.")


# Compare all retention models
comparison_file = RESULTS_DIR / "retention_model_comparison_with_hgb.csv"

if comparison_file.exists():

    comparison = pd.read_csv(comparison_file)

    print("\n" + "-" * 70)
    print("RETENTION MODEL COMPARISON")
    print("-" * 70)

    print(comparison.to_string(index=False))

    comparison.to_csv(
        RESULTS_DIR / "phase8_retention_model_evaluation.csv",
        index=False
    )

else:
    print("Retention comparison file not found.")


# ==============================================================
# 2. FUTURE VALUE MODEL EVALUATION
# ==============================================================

print("\n" + "=" * 70)
print("2. FUTURE VALUE MODEL EVALUATION")
print("=" * 70)

value_file = RESULTS_DIR / "hgb_future_value_model_results.csv"

if value_file.exists():

    value_results = pd.read_csv(value_file)

    print("\nHGB Future-Value Regressor Results:")
    print(value_results.to_string(index=False))

else:
    print("HGB future-value results file not found.")


# ==============================================================
# 3. FUTURE VALUE VS BASELINE
# ==============================================================

value_prediction_file = RESULTS_DIR / "hgb_future_value_predictions.csv"

if value_prediction_file.exists():

    value_predictions = pd.read_csv(value_prediction_file)

    print("\n" + "-" * 70)
    print("FUTURE VALUE MODEL VS MEAN BASELINE")
    print("-" * 70)

    if "Actual_Future_Value" in value_predictions.columns:
        actual = value_predictions["Actual_Future_Value"]
    elif "future_spend" in value_predictions.columns:
        actual = value_predictions["future_spend"]
    else:
        actual = None

    if actual is not None:

        predicted = value_predictions["Predicted_Future_Value"]

        mean_prediction = np.full(
            len(actual),
            actual.mean()
        )

        hgb_mae = mean_absolute_error(actual, predicted)
        hgb_rmse = np.sqrt(mean_squared_error(actual, predicted))
        hgb_r2 = r2_score(actual, predicted)

        baseline_mae = mean_absolute_error(
            actual,
            mean_prediction
        )

        baseline_rmse = np.sqrt(
            mean_squared_error(
                actual,
                mean_prediction
            )
        )

        baseline_r2 = r2_score(
            actual,
            mean_prediction
        )

        value_evaluation = pd.DataFrame({
            "Model": [
                "Mean Baseline",
                "HGB Regressor"
            ],
            "MAE": [
                baseline_mae,
                hgb_mae
            ],
            "RMSE": [
                baseline_rmse,
                hgb_rmse
            ],
            "R2": [
                baseline_r2,
                hgb_r2
            ]
        })

        print(value_evaluation.to_string(index=False))

        value_evaluation.to_csv(
            RESULTS_DIR / "phase8_value_model_evaluation.csv",
            index=False
        )


# ==============================================================
# 4. UPLIFT MODEL EVALUATION
# ==============================================================

print("\n" + "=" * 70)
print("3. TWO-MODEL UPLIFT EVALUATION")
print("=" * 70)

uplift_model_file = (
    RESULTS_DIR /
    "criteo_two_model_model_results.csv"
)

uplift_topk_file = (
    RESULTS_DIR /
    "criteo_two_model_top_k.csv"
)

uplift_decile_file = (
    RESULTS_DIR /
    "criteo_two_model_decile_summary.csv"
)

if uplift_model_file.exists():

    uplift_model_results = pd.read_csv(
        uplift_model_file
    )

    print("\nTwo-Model Uplift Model Results:")
    print(
        uplift_model_results.to_string(index=False)
    )

if uplift_topk_file.exists():

    uplift_topk = pd.read_csv(
        uplift_topk_file
    )

    print("\n" + "-" * 70)
    print("TOP-K UPLIFT EVALUATION")
    print("-" * 70)

    print(
        uplift_topk.to_string(index=False)
    )

if uplift_decile_file.exists():

    uplift_deciles = pd.read_csv(
        uplift_decile_file
    )

    print("\n" + "-" * 70)
    print("UPLIFT DECILE EVALUATION")
    print("-" * 70)

    print(
        uplift_deciles.to_string(index=False)
    )


# ==============================================================
# 5. INTEGRATED PRIORITY EVALUATION
# ==============================================================

print("\n" + "=" * 70)
print("4. INTEGRATED PRIORITY ENGINE EVALUATION")
print("=" * 70)

strategy_file = (
    RESULTS_DIR /
    "strategy_comparison.csv"
)

if strategy_file.exists():

    strategy = pd.read_csv(
        strategy_file
    )

    print("\nStrategy Comparison:")
    print(
        strategy.to_string(index=False)
    )

    strategy.to_csv(
        RESULTS_DIR /
        "phase8_strategy_evaluation.csv",
        index=False
    )


# ==============================================================
# 6. PRIORITY MATRIX
# ==============================================================

matrix_file = (
    RESULTS_DIR /
    "priority_matrix.csv"
)

if matrix_file.exists():

    matrix = pd.read_csv(
        matrix_file
    )

    print("\n" + "-" * 70)
    print("PRIORITY MATRIX")
    print("-" * 70)

    print(
        matrix.to_string(index=False)
    )

    matrix.to_csv(
        RESULTS_DIR /
        "phase8_priority_matrix_evaluation.csv",
        index=False
    )


# ==============================================================
# 7. CUSTOMER SEGMENT EVALUATION
# ==============================================================

segment_file = (
    RESULTS_DIR /
    "customer_segment_profiles.csv"
)

if segment_file.exists():

    segments = pd.read_csv(
        segment_file
    )

    print("\n" + "-" * 70)
    print("CUSTOMER SEGMENT PROFILES")
    print("-" * 70)

    print(
        segments.to_string(index=False)
    )


# ==============================================================
# 8. KEY FINDINGS
# ==============================================================

print("\n" + "=" * 70)
print("PHASE 8 - KEY EVALUATION FINDINGS")
print("=" * 70)

print("""
1. The HGB Classifier provides the PPT-specified retention-risk model.

2. Retention-model performance is compared against Logistic Regression,
   Random Forest and Gradient Boosting rather than assuming HGB is the
   best-performing model.

3. The HGB Regressor provides predicted future customer value.

4. Future-value prediction is evaluated against a mean baseline.

5. The two-model uplift framework is evaluated separately on the Criteo
   experimental dataset.

6. Uplift performance is examined using top-K observed uplift and
   predicted-uplift rankings.

7. The integrated banking framework combines retention risk and
   predicted future value.

8. Criteo individual-level uplift scores are not assigned to banking
   customers because randomized treatment/control outcomes are not
   available for the banking dataset.

9. Therefore, causal incremental retention benefit from individual
   treatment targeting cannot be established for the banking customers
   using the current dataset.
""")

print("\n" + "=" * 70)
print("PHASE 8 - EVALUATION COMPLETED")
print("=" * 70)