"""
OAR-AI Configuration
All paths, constants, and hyperparameters live here.
Edit TRAIN_PATH / TEST_PATH to match your local setup.
"""
import os

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_RAW    = os.path.join(BASE_DIR, "data", "raw")
DATA_SPLITS = os.path.join(BASE_DIR, "data", "splits")
DATA_OUT    = os.path.join(BASE_DIR, "data", "outputs")
MODELS_DIR  = os.path.join(BASE_DIR, "models")
VISUALS_DIR = os.path.join(BASE_DIR, "visuals")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

TRAIN_PATH  = os.path.join(DATA_SPLITS, "odisha_train.xlsx")
TEST_PATH   = os.path.join(DATA_SPLITS, "odisha_test.xlsx")
RAW_CSV     = os.path.join(DATA_RAW,    "Odisha_Disaster_Combined_Dataset.csv")
FULL_XLSX   = os.path.join(DATA_RAW,    "odisha_preprocessed_full.xlsx")

XGB_MODEL_PATH = os.path.join(MODELS_DIR, "odisha_xgboost_multihazard.json")
RF_MODEL_PATH  = os.path.join(MODELS_DIR, "odisha_rf_multihazard.pkl")
PRED_CSV_PATH  = os.path.join(DATA_OUT,   "odisha_predictions.csv")
REPORT_PATH    = os.path.join(REPORTS_DIR,"research_report.md")

# ── Data ──────────────────────────────────────────────────────────────────────
FEATURE_COLS = [
    "EVI", "NDVI", "NDWI", "elevation", "humidity",
    "rainfall", "rainfall_variability", "slope",
    "soil_moisture", "soil_type", "temp",
    "LULC_10", "LULC_30", "LULC_40",
    "LULC_50", "LULC_60", "LULC_80", "LULC_95",
]
COORD_COLS  = ["latitude", "longitude"]
TARGET_COL  = "label"

# Label mapping (validated from LabelEncoder alphabetical order)
CLASSES     = ["drought", "flood", "normal"]   # index = integer label
CLASS_MAP   = {0: "drought", 1: "flood", 2: "normal"}

# Odisha geographic bounds (validated)
LAT_BOUNDS  = (17.0, 23.0)
LON_BOUNDS  = (81.0, 88.0)

# ── Training ──────────────────────────────────────────────────────────────────
SEED        = 42
CV_FOLDS    = 5
SMOTE_K     = 5

XGB_PARAMS  = dict(
    objective        = "multi:softprob",
    num_class        = 3,
    n_estimators     = 400,
    max_depth        = 6,
    learning_rate    = 0.05,
    subsample        = 0.80,
    colsample_bytree = 0.75,
    reg_alpha        = 0.1,
    reg_lambda       = 1.5,
    eval_metric      = "mlogloss",
    random_state     = SEED,
    n_jobs           = -1,
    verbosity        = 0,
)

RF_PARAMS   = dict(
    n_estimators  = 300,
    max_depth     = 12,
    min_samples_leaf = 4,
    max_features  = "sqrt",
    class_weight  = "balanced",
    random_state  = SEED,
    n_jobs        = -1,
)

# ── Visuals ───────────────────────────────────────────────────────────────────
COLORS  = {"drought": "#E67E22", "flood": "#2980B9", "normal": "#27AE60"}
BG      = "#0A0E14"
PANEL   = "#0F1620"
BORDER  = "#1B2838"
SUB     = "#7A9BB5"
TEXT    = "#E8F0F7"
GOLD    = "#FFD700"
