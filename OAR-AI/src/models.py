"""
src/models.py
─────────────
Model builders and training.
XGBoost (primary) + Random Forest (baseline).

Key decisions documented:
  • objective='multi:softprob'  → enables predict_proba() for AUC-ROC
  • No eval_set in fit()        → zero test-data contact during training
  • class_weight='balanced'     → RF handles imbalance natively
"""
import joblib
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import XGB_PARAMS, RF_PARAMS, XGB_MODEL_PATH, RF_MODEL_PATH

from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier


# ── Builders ──────────────────────────────────────────────────────────────────

def build_xgb() -> XGBClassifier:
    """
    XGBoost multi-class classifier.
    objective='multi:softprob' returns calibrated (n, 3) probability
    matrix from predict_proba() — required for AUC-ROC computation.
    """
    return XGBClassifier(**XGB_PARAMS)


def build_rf() -> RandomForestClassifier:
    """Random Forest baseline with balanced class weights."""
    return RandomForestClassifier(**RF_PARAMS)


# ── Training ──────────────────────────────────────────────────────────────────

def train(model, X_train_bal, y_train_bal, name: str = ""):
    """
    Fit a model on SMOTE-balanced training data.
    No eval_set — test data is never contacted during training.
    """
    model.fit(X_train_bal, y_train_bal)
    tag = f" ({name})" if name else ""
    print(f"  ✅ Model trained{tag}")
    return model


# ── Persistence ───────────────────────────────────────────────────────────────

def save_models(xgb_model, rf_model, verbose: bool = True):
    xgb_model.save_model(XGB_MODEL_PATH)
    joblib.dump(rf_model, RF_MODEL_PATH)
    if verbose:
        print(f"  [models] XGBoost saved → {XGB_MODEL_PATH}")
        print(f"  [models] RF saved      → {RF_MODEL_PATH}")


def load_models():
    """Load previously trained models from disk."""
    xgb = build_xgb()
    xgb.load_model(XGB_MODEL_PATH)
    rf  = joblib.load(RF_MODEL_PATH)
    return xgb, rf
