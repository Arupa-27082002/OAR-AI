"""
OAR-AI — Odisha Agri-Risk AI
═════════════════════════════
Main entry point. Run:

    python main.py            # full pipeline
    python main.py --skip-cv  # skip 5-fold CV (faster)

Outputs
───────
  data/outputs/odisha_predictions.csv
  models/odisha_xgboost_multihazard.json
  models/odisha_rf_multihazard.pkl
  visuals/fig1_class_distribution.png  … fig9_spatial_map.png
  reports/research_report.md
  reports/research_report.html
"""
import argparse
import sys
import os
import numpy as np
import pandas as pd

# ── Resolve imports from project root ─────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from config import CLASSES, PRED_CSV_PATH
from src.data_loader   import load_splits
from src.preprocessing import apply_smote
from src.models        import build_xgb, build_rf, train, save_models
from src.evaluate      import cross_validate_model, evaluate_test
from src.visualize     import generate_all
from src.report        import generate_report


# ── Banner ────────────────────────────────────────────────────────────────────
BANNER = """
╔══════════════════════════════════════════════════════════════════════╗
║   OAR-AI  ·  Odisha Agri-Risk AI                                    ║
║   Multi-Hazard Classification: Flood · Drought · Normal             ║
║   XGBoost (primary)  +  Random Forest (baseline)                    ║
║   4 Metrics: AUC-ROC · F1-Macro · Accuracy · Cohen's Kappa         ║
╚══════════════════════════════════════════════════════════════════════╝
"""


def main(skip_cv: bool = False):
    print(BANNER)

    # ── 1. Load & validate ────────────────────────────────────────────────────
    data = load_splits()
    X_train      = data["X_train"]
    y_train      = data["y_train"]
    X_test       = data["X_test"]
    y_test       = data["y_test"]
    coords_test  = data["coords_test"]

    # ── 2. SMOTE (for final training) ─────────────────────────────────────────
    X_bal, y_bal = apply_smote(X_train, y_train)

    # ── 3. Cross-validation (SMOTE inside each fold) ──────────────────────────
    cv_xgb = cv_rf = None
    if not skip_cv:
        print("\n" + "─" * 60)
        print("  CROSS-VALIDATION")
        print("─" * 60)
        cv_xgb = cross_validate_model(build_xgb, X_train, y_train, "XGBoost")
        cv_rf  = cross_validate_model(build_rf,  X_train, y_train, "Random Forest")
    else:
        print("\n  [CV] Skipped (--skip-cv flag set)")
        # Dummy CV dicts so downstream code works
        import numpy as np
        dummy = {k: np.array([0.0]*5) for k in
                 ["test_accuracy","test_f1_macro","test_roc_auc_ovr","test_bal_acc"]}
        cv_xgb = cv_rf = dummy

    # ── 4. Train final models ─────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("  FINAL MODEL TRAINING")
    print("─" * 60)
    xgb_model = train(build_xgb(), X_bal, y_bal, "XGBoost")
    rf_model  = train(build_rf(),  X_bal, y_bal, "Random Forest")

    # ── 5. Test-set evaluation ────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("  TEST SET EVALUATION")
    print("─" * 60)
    xr = evaluate_test(xgb_model, X_test, y_test, "XGBoost")
    rr = evaluate_test(rf_model,  X_test, y_test, "Random Forest")
    results = [xr, rr]

    # ── 6. Save predictions CSV ───────────────────────────────────────────────
    pred_df = coords_test.copy()
    pred_df["actual"]        = [CLASSES[i] for i in y_test]
    pred_df["xgb_predicted"] = [CLASSES[i] for i in xr["y_pred"]]
    pred_df["rf_predicted"]  = [CLASSES[i] for i in rr["y_pred"]]
    pred_df["xgb_correct"]   = pred_df["actual"] == pred_df["xgb_predicted"]
    pred_df["rf_correct"]    = pred_df["actual"] == pred_df["rf_predicted"]
    for ci, cls in enumerate(CLASSES):
        pred_df[f"p_{cls}"] = xr["y_proba"][:, ci].round(4)
    pred_df.to_csv(PRED_CSV_PATH, index=False)
    print(f"\n  [csv] Predictions → {PRED_CSV_PATH}")

    # ── 7. Save models ────────────────────────────────────────────────────────
    save_models(xgb_model, rf_model)

    # ── 8. All visualisations ─────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("  VISUALISATIONS")
    print("─" * 60)
    generate_all(
        X_train=X_train, y_train=y_train, y_bal=y_bal,
        results=results, cv_xgb=cv_xgb, cv_rf=cv_rf,
        xgb_model=xgb_model,
        coords_test=coords_test, y_test=y_test,
    )

    # ── 9. Research report ────────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("  RESEARCH REPORT")
    print("─" * 60)
    generate_report(results, cv_xgb, cv_rf, y_train, y_test)

    # ── 10. Final summary ─────────────────────────────────────────────────────
    print("\n" + "═" * 60)
    print("  PIPELINE COMPLETE")
    print("═" * 60)
    print(f"  {'Model':15s}  {'AUC':>7s}  {'F1':>7s}  {'Acc':>7s}  {'κ':>7s}")
    print(f"  {'─'*52}")
    for r in results:
        print(f"  {r['name']:15s}  "
              f"{r['auc']:.4f}   {r['f1']:.4f}   "
              f"{r['acc']:.4f}   {r['kappa']:.4f}")
    print(f"  {'─'*52}")
    print(f"\n  Outputs saved to:")
    print(f"    data/outputs/   models/   visuals/   reports/")
    print("═" * 60 + "\n")


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OAR-AI Pipeline")
    parser.add_argument("--skip-cv", action="store_true",
                        help="Skip cross-validation (faster run)")
    args = parser.parse_args()
    main(skip_cv=args.skip_cv)
