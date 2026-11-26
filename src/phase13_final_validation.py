"""
PHASE 13 - FINAL VALIDATION
Run from the project root:
python src/phase13_final_validation.py
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

required = [
    "phase12_main_risk_value_priority.csv",
    "phase12_main_risk_value_summary.csv",
    "phase12_main_risk_value_matrix.csv",
    "phase12_synthetic_three_way_priority.csv",
    "phase12_synthetic_three_way_summary.csv",
    "phase12_synthetic_three_way_groups.csv",
    "phase12_synthetic_three_way_top_k.csv",
    "banking_v2_uplift_predictions.csv",
    "hgb_customer_risk_scores.csv",
    "hgb_customer_future_value.csv",
    "customer_segments.csv",
    "phase8_retention_model_evaluation.csv",
    "phase8_value_model_evaluation.csv",
]

print("=" * 78)
print("PHASE 13 - FINAL PROJECT VALIDATION")
print("=" * 78)

missing = []
for f in required:
    p = RESULTS / f
    if p.exists():
        print(f"[OK] {f}")
    else:
        print(f"[MISSING] {f}")
        missing.append(f)

main = pd.read_csv(RESULTS / "phase12_main_risk_value_priority.csv")
print("\nMain customer count:", len(main))
if "Risk_Value_Priority" in main.columns:
    print(main["Risk_Value_Priority"].value_counts().to_string())

three = pd.read_csv(RESULTS / "phase12_synthetic_three_way_priority.csv")
print("\nSynthetic three-way customers:", len(three))
if "Priority" in three.columns:
    print(three["Priority"].value_counts().to_string())

print("\nValidation status:", "PASS" if not missing else "CHECK MISSING FILES")
