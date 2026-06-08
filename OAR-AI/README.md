# OAR-AI — Odisha Agri-Risk AI

Multi-hazard geospatial classification for Odisha, India.
Predicts **Flood**, **Drought**, or **Normal** conditions from
remote-sensing and hydro-climatic features.

---

## Folder Structure

```
OAR-AI/
│
├── main.py                   ← single entry point
├── config.py                 ← all paths, constants, hyperparameters
├── requirements.txt
├── README.md
│
├── src/
│   ├── data_loader.py        ← load + validate train/test splits
│   ├── preprocessing.py      ← SMOTE balancing (leak-free)
│   ├── models.py             ← XGBoost + Random Forest builders
│   ├── evaluate.py           ← CV + test-set evaluation (4 metrics)
│   ├── visualize.py          ← all 9 research-grade figures
│   └── report.py             ← Markdown + HTML report generator
│
├── data/
│   ├── raw/
│   │   ├── Odisha_Disaster_Combined_Dataset.csv
│   │   └── odisha_preprocessed_full.xlsx
│   ├── splits/
│   │   ├── odisha_train.xlsx
│   │   └── odisha_test.xlsx
│   └── outputs/
│       └── odisha_predictions.csv
│
├── models/
│   ├── odisha_xgboost_multihazard.json
│   └── odisha_rf_multihazard.pkl
│
├── visuals/
│   ├── fig1_class_distribution.png
│   ├── fig2_correlation_heatmap.png
│   ├── fig3_confusion_matrices.png
│   ├── fig4_roc_curves.png
│   ├── fig5_pr_curves.png
│   ├── fig6_feature_importance.png
│   ├── fig7_cv_results.png
│   ├── fig8_performance_dashboard.png
│   └── fig9_spatial_map.png
│
└── reports/
    ├── research_report.md
    └── research_report.html
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run full pipeline
python main.py

# 3. Skip CV for a faster run
python main.py --skip-cv
```

Data files in `data/splits/` are already included.
Edit `config.py` to change paths or hyperparameters.

---

## Classes

| Label | Class | Train count | Train % |
|---|---|---|---|
| 0 | Drought | 235 | 4.8% |
| 1 | Flood | 3,350 | 69.1% |
| 2 | Normal | 1,267 | 26.1% |

---

## Features (18)

| Group | Features |
|---|---|
| Vegetation | EVI, NDVI |
| Water | NDWI |
| Terrain | elevation, slope |
| Climate | humidity, temp, rainfall, rainfall_variability |
| Soil | soil_moisture, soil_type |
| Land use | LULC_10, LULC_30, LULC_40, LULC_50, LULC_60, LULC_80, LULC_95 |

All features are z-score standardised. LULC columns are binary
one-hot encoded from ESA WorldCover.

---

## Evaluation Metrics

| Rank | Metric | Rationale |
|---|---|---|
| 🥇 | AUC-ROC (macro OvR) | Threshold-independent; imbalance-robust |
| 🥈 | F1-Score (macro) | Equal weight across all 3 classes |
| 🥉 | Accuracy | Standard; supplementary with imbalanced data |
| ◈ | Cohen's Kappa | Chance-corrected agreement |

---

## Study Area

Odisha, India
- Latitude: 17.8 – 22.5 °N
- Longitude: 81.4 – 87.5 °E
- Covers Mahanadi / Brahmani delta (flood-prone) and
  interior/western zones (drought-prone)
