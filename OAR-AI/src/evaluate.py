"""
src/evaluate.py
───────────────
Cross-validation and test-set evaluation.

Top-4 metrics (rationale in docstrings):
  1. AUC-ROC (macro OvR)  — primary; threshold-independent, imbalance-robust
  2. F1-Score (macro)      — equally weights all classes; penalises drought miss
  3. Accuracy              — intuitive; misleading alone with 14:1 imbalance
  4. Cohen's Kappa         — chance-corrected agreement
"""
import numpy as np
import pandas as pd
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import SEED, CV_FOLDS, CLASSES

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import label_binarize
from sklearn.metrics import (
    classification_report, accuracy_score,
    f1_score, roc_auc_score, cohen_kappa_score,
    average_precision_score,
)
from src.preprocessing import smote_pipeline


# ── Cross-validation ──────────────────────────────────────────────────────────

CV_SCORING = {
    "accuracy":    "accuracy",
    "f1_macro":    "f1_macro",
    "roc_auc_ovr": "roc_auc_ovr",
    "bal_acc":     "balanced_accuracy",
}


def cross_validate_model(model_fn,
                          X_train: pd.DataFrame,
                          y_train: pd.Series,
                          name:    str = "",
                          verbose: bool = True) -> dict:
    """
    5-fold stratified CV with SMOTE applied inside each fold.

    Parameters
    ----------
    model_fn : callable — returns an unfitted model (e.g. build_xgb)
    X_train  : raw (unbalanced) training features
    y_train  : raw training labels
    """
    pipe = smote_pipeline(model_fn())
    cv   = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)

    if verbose:
        print(f"\n  [CV] {name} — {CV_FOLDS}-fold stratified (SMOTE per fold)…")

    results = cross_validate(
        pipe, X_train, y_train,
        cv=cv, scoring=CV_SCORING,
        n_jobs=-1, return_train_score=False,
    )

    if verbose:
        _print_cv(results, name)

    return results


def _print_cv(results: dict, name: str):
    labels = [
        ("AUC-ROC (OvR)",  "test_roc_auc_ovr"),
        ("F1 Macro",        "test_f1_macro"),
        ("Accuracy",        "test_accuracy"),
        ("Balanced Acc",    "test_bal_acc"),
    ]
    print(f"\n  {'─'*58}")
    print(f"  {name} — {CV_FOLDS}-Fold CV Results")
    print(f"  {'─'*58}")
    print(f"  {'Metric':20s}  {'Mean':>8s}  {'Std':>7s}  Folds")
    print(f"  {'─'*58}")
    for lbl, key in labels:
        v = results[key]
        fold_str = ", ".join(f"{x*100:.1f}" for x in v)
        print(f"  {lbl:20s}  {v.mean()*100:7.2f}%  "
              f"{v.std()*100:6.2f}%  [{fold_str}]")
    print(f"  {'─'*58}")


# ── Test-set evaluation ───────────────────────────────────────────────────────

def evaluate_test(model,
                  X_test:  pd.DataFrame,
                  y_test:  pd.Series,
                  name:    str = "",
                  verbose: bool = True) -> dict:
    """
    Full test-set evaluation with 4 primary metrics + classification report.

    Returns
    -------
    dict : metric scores + y_pred + y_proba
    """
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)        # (n, 3)
    y_bin   = label_binarize(y_test, classes=[0, 1, 2])

    acc   = accuracy_score(y_test, y_pred)
    f1    = f1_score(y_test, y_pred, average="macro")
    auc   = roc_auc_score(y_bin, y_proba, multi_class="ovr", average="macro")
    kappa = cohen_kappa_score(y_test, y_pred)
    ap    = average_precision_score(y_bin, y_proba, average="macro")

    if verbose:
        print(f"\n  {'═'*58}")
        print(f"  {name} — TEST SET PERFORMANCE")
        print(f"  {'═'*58}")
        print(f"  🥇 AUC-ROC  (macro OvR)  : {auc:.4f}  ← primary metric")
        print(f"  🥈 F1 Score (macro)      : {f1:.4f}")
        print(f"  🥉 Accuracy              : {acc:.4f}")
        print(f"  ◈  Cohen's Kappa         : {kappa:.4f}")
        print(f"  ◈  Avg Precision (macro) : {ap:.4f}")
        print(f"\n{classification_report(y_test, y_pred, target_names=CLASSES)}")

    from sklearn.metrics import confusion_matrix
    return dict(
        name=name,
        y_pred=y_pred, y_proba=y_proba,
        acc=acc, f1=f1, auc=auc, kappa=kappa, ap=ap,
        cm=confusion_matrix(y_test, y_pred),
    )
