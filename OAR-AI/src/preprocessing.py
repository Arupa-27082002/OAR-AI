"""
src/preprocessing.py
────────────────────
SMOTE balancing — applied correctly:
  • apply_smote()    → used for final model training only
  • smote_pipeline() → returns an imblearn Pipeline for leak-free CV
                       (SMOTE re-fitted inside each fold)
"""
import numpy as np
import pandas as pd
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import SEED, SMOTE_K, CLASSES

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline


def apply_smote(X_train: pd.DataFrame,
                y_train: pd.Series,
                verbose: bool = True):
    """
    Apply SMOTE to the full training set.
    Use only for training the final model — never before CV.

    Returns
    -------
    X_bal : np.ndarray   (balanced feature matrix)
    y_bal : np.ndarray   (balanced label vector)
    """
    smote = SMOTE(random_state=SEED, k_neighbors=SMOTE_K)
    X_bal, y_bal = smote.fit_resample(X_train, y_train)

    if verbose:
        before = dict(pd.Series(y_train).value_counts().sort_index()
                      .rename(dict(enumerate(CLASSES))))
        after  = dict(pd.Series(y_bal).value_counts().sort_index()
                      .rename(dict(enumerate(CLASSES))))
        print("\n  SMOTE BALANCING")
        print(f"  Before : {before}")
        print(f"  After  : {after}")

    return X_bal, y_bal


def smote_pipeline(classifier) -> ImbPipeline:
    """
    Wrap a classifier in an imblearn Pipeline with SMOTE as the first step.
    Used for cross-validation — SMOTE is applied inside each fold,
    so validation folds are never seen by the oversampler.

    Parameters
    ----------
    classifier : unfitted sklearn/xgboost estimator

    Returns
    -------
    ImbPipeline : imblearn Pipeline(smote → clf)
    """
    return ImbPipeline([
        ("smote", SMOTE(random_state=SEED, k_neighbors=SMOTE_K)),
        ("clf",   classifier),
    ])
