"""
src/visualize.py
────────────────
All 9 research-grade figures.
Dark theme throughout; every figure saved to visuals/.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import (
    FEATURE_COLS, CLASSES, COLORS,
    BG, PANEL, BORDER, SUB, TEXT, GOLD,
    VISUALS_DIR,
)
from sklearn.preprocessing import label_binarize
from sklearn.metrics import (
    roc_curve, roc_auc_score,
    precision_recall_curve, average_precision_score,
    f1_score,
)


# ── Shared helpers ────────────────────────────────────────────────────────────

def _ax(ax, title=""):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=SUB, labelsize=8.5)
    for s in ax.spines.values():
        s.set_edgecolor(BORDER)
    ax.xaxis.label.set_color(SUB)
    ax.yaxis.label.set_color(SUB)
    if title:
        ax.set_title(title, color=TEXT, fontsize=10.5,
                     fontweight="bold", pad=8)


def _save(fig, filename):
    path = os.path.join(VISUALS_DIR, filename)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  [fig] {path}")
    return path


# ── Figure 1: Class distribution before / after SMOTE ────────────────────────

def plot_class_distribution(y_train, y_bal):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor(BG)
    fig.suptitle("Class Distribution — Before & After SMOTE",
                 color=TEXT, fontsize=13, fontweight="bold")
    for ax, y, title in zip(
        axes,
        [y_train, y_bal],
        ["Before SMOTE (Training Set)", "After SMOTE (Balanced)"],
    ):
        counts = pd.Series(y).value_counts().sort_index()
        names  = [CLASSES[i] for i in counts.index]
        bars   = ax.bar(names, counts.values,
                        color=[COLORS[n] for n in names],
                        edgecolor=BORDER, linewidth=0.8)
        for bar, v in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 40,
                    f"{v:,}", ha="center", color=TEXT,
                    fontsize=11, fontweight="bold")
        _ax(ax, title)
        ax.set_ylabel("Count")
    plt.tight_layout(pad=2)
    return _save(fig, "fig1_class_distribution.png")


# ── Figure 2: Feature correlation heatmap ────────────────────────────────────

def plot_correlation_heatmap(X_train, y_train):
    df   = X_train.copy()
    df["label"] = y_train.values
    corr = df.corr()

    fig, ax = plt.subplots(figsize=(16, 13))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)

    im = ax.imshow(corr.values, cmap="RdYlBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(corr)))
    ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right",
                       fontsize=8, color=SUB)
    ax.set_yticklabels(corr.columns, fontsize=8, color=SUB)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=5.5,
                    color="white" if abs(v) > 0.5 else SUB)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.ax.yaxis.set_tick_params(color=SUB)
    plt.setp(cb.ax.yaxis.get_ticklabels(), color=SUB)
    ax.set_title("Feature Correlation Matrix (features + label)",
                 color=TEXT, fontsize=12, fontweight="bold", pad=10)
    for sp in ax.spines.values():
        sp.set_edgecolor(BORDER)
    plt.tight_layout()
    return _save(fig, "fig2_correlation_heatmap.png")


# ── Figure 3: Confusion matrices (both models) ───────────────────────────────

def plot_confusion_matrices(results):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor(BG)
    fig.suptitle("Confusion Matrices — XGBoost vs Random Forest",
                 color=TEXT, fontsize=13, fontweight="bold")
    for ax, r in zip(axes, results):
        cm = r["cm"]
        ax.set_facecolor(PANEL)
        ax.imshow(cm, cmap="YlOrRd", aspect="auto")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() * 0.45 else SUB,
                        fontsize=13, fontweight="bold")
        ax.set_xticks([0, 1, 2])
        ax.set_yticks([0, 1, 2])
        ax.set_xticklabels(CLASSES, color=SUB, fontsize=9)
        ax.set_yticklabels(CLASSES, color=SUB, fontsize=9)
        ax.set_xlabel("Predicted", color=SUB)
        ax.set_ylabel("Actual",    color=SUB)
        _ax(ax, r["name"])
        for sp in ax.spines.values():
            sp.set_edgecolor(COLORS["flood"])
            sp.set_linewidth(1.5)
    plt.tight_layout(pad=2)
    return _save(fig, "fig3_confusion_matrices.png")


# ── Figure 4: ROC curves (3 classes × 2 models) ──────────────────────────────

def plot_roc_curves(results, y_test):
    y_bin   = label_binarize(y_test, classes=[0, 1, 2])
    mcolors = [COLORS["flood"], COLORS["drought"]]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.patch.set_facecolor(BG)
    fig.suptitle("One-vs-Rest ROC Curves — XGBoost & Random Forest",
                 color=TEXT, fontsize=13, fontweight="bold")
    for ci, cls in enumerate(CLASSES):
        ax = axes[ci]
        for r, mc in zip(results, mcolors):
            fpr, tpr, _ = roc_curve(y_bin[:, ci], r["y_proba"][:, ci])
            auc = roc_auc_score(y_bin[:, ci], r["y_proba"][:, ci])
            ax.plot(fpr, tpr, color=mc, lw=2.2,
                    label=f"{r['name']}  AUC={auc:.3f}")
            ax.fill_between(fpr, tpr, alpha=0.07, color=mc)
        ax.plot([0, 1], [0, 1], "--", color=SUB, lw=1, alpha=0.5)
        _ax(ax, f"ROC — {cls.capitalize()}")
        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
        ax.legend(facecolor=PANEL, labelcolor=TEXT,
                  edgecolor=BORDER, fontsize=9)
        for sp in ax.spines.values():
            sp.set_edgecolor(list(COLORS.values())[ci])
            sp.set_linewidth(1.4)
    plt.tight_layout(pad=2)
    return _save(fig, "fig4_roc_curves.png")


# ── Figure 5: Precision-Recall curves ────────────────────────────────────────

def plot_pr_curves(results, y_test):
    y_bin   = label_binarize(y_test, classes=[0, 1, 2])
    mcolors = [COLORS["flood"], COLORS["drought"]]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.patch.set_facecolor(BG)
    fig.suptitle("Precision-Recall Curves — Critical for Drought (minority class)",
                 color=TEXT, fontsize=13, fontweight="bold")
    for ci, cls in enumerate(CLASSES):
        ax = axes[ci]
        for r, mc in zip(results, mcolors):
            prec, rec, _ = precision_recall_curve(
                y_bin[:, ci], r["y_proba"][:, ci])
            ap = average_precision_score(y_bin[:, ci], r["y_proba"][:, ci])
            ax.plot(rec, prec, color=mc, lw=2.2,
                    label=f"{r['name']}  AP={ap:.3f}")
            ax.fill_between(rec, prec, alpha=0.07, color=mc)
        _ax(ax, f"PR — {cls.capitalize()}")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.legend(facecolor=PANEL, labelcolor=TEXT,
                  edgecolor=BORDER, fontsize=9)
        for sp in ax.spines.values():
            sp.set_edgecolor(list(COLORS.values())[ci])
            sp.set_linewidth(1.4)
    plt.tight_layout(pad=2)
    return _save(fig, "fig5_pr_curves.png")


# ── Figure 6: XGBoost feature importance ─────────────────────────────────────

def plot_feature_importance(xgb_model):
    imp   = xgb_model.feature_importances_
    order = np.argsort(imp)
    names = [FEATURE_COLS[i] for i in order]
    vals  = imp[order]
    bar_colors = [GOLD if i >= len(order) - 5 else COLORS["flood"]
                  for i in range(len(order))]

    fig, ax = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)
    bars = ax.barh(names, vals, color=bar_colors,
                   alpha=0.85, edgecolor=BORDER)
    for b, v in zip(bars, vals):
        ax.text(v + 0.001, b.get_y() + b.get_height() / 2,
                f"{v:.3f}", va="center", color=TEXT, fontsize=8)
    ax.axvline(imp.mean(), color=SUB, lw=1.2, ls="--",
               alpha=0.7, label="Mean importance")
    ax.legend(facecolor=PANEL, labelcolor=SUB, edgecolor=BORDER)
    _ax(ax, "Feature Importance (XGBoost Gain) — Top 5 in gold")
    ax.set_xlabel("Importance Score")
    plt.tight_layout()
    return _save(fig, "fig6_feature_importance.png")


# ── Figure 7: CV per-fold bar chart ──────────────────────────────────────────

def plot_cv_results(cv_xgb, cv_rf):
    metrics = [
        ("test_roc_auc_ovr", "AUC-ROC"),
        ("test_f1_macro",    "F1 Macro"),
        ("test_accuracy",    "Accuracy"),
    ]
    mc = [COLORS["flood"], COLORS["drought"]]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.patch.set_facecolor(BG)
    fig.suptitle("5-Fold CV Results — XGBoost vs RF (SMOTE per fold, no leakage)",
                 color=TEXT, fontsize=13, fontweight="bold")
    for ax, (key, label) in zip(axes, metrics):
        x = np.arange(5)
        w = 0.35
        for i, (cv, name, c) in enumerate([
            (cv_xgb, "XGBoost", mc[0]),
            (cv_rf,  "RF",      mc[1]),
        ]):
            vals = cv[key] * 100
            bars = ax.bar(x + i * w, vals, w, color=c, alpha=0.82,
                          edgecolor=BORDER,
                          label=f"{name}  μ={vals.mean():.1f}%")
            ax.axhline(vals.mean(), color=c, lw=1.5, ls="--", alpha=0.7)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.3,
                        f"{v:.1f}", ha="center", color=TEXT, fontsize=7.5)
        ax.set_xticks(x + w / 2)
        ax.set_xticklabels([f"F{i+1}" for i in range(5)], color=SUB)
        lo = min(cv_xgb[key].min(), cv_rf[key].min()) * 100 - 5
        hi = max(cv_xgb[key].max(), cv_rf[key].max()) * 100 + 7
        ax.set_ylim(max(0, lo), min(100, hi))
        _ax(ax, label)
        ax.set_ylabel("Score (%)")
        ax.legend(facecolor=PANEL, labelcolor=TEXT,
                  edgecolor=BORDER, fontsize=8)
    plt.tight_layout(pad=2)
    return _save(fig, "fig7_cv_results.png")


# ── Figure 8: 4-metric performance dashboard ─────────────────────────────────

def plot_performance_dashboard(results, cv_xgb, cv_rf):
    key_map  = {"AUC-ROC": "auc", "F1 Macro": "f1",
                "Accuracy": "acc", "Kappa": "kappa"}
    cv_map   = {"AUC-ROC": "test_roc_auc_ovr", "F1 Macro": "test_f1_macro",
                "Accuracy": "test_accuracy", "Kappa": "test_bal_acc"}
    metrics  = ["AUC-ROC", "F1 Macro", "Accuracy", "Kappa"]

    fig = plt.figure(figsize=(20, 10), facecolor=BG)
    gs  = gridspec.GridSpec(2, 4, figure=fig, hspace=0.45, wspace=0.35)
    fig.suptitle("OAR-AI — Full Performance Dashboard  (4 Metrics × CV + Test)",
                 color=TEXT, fontsize=14, fontweight="bold")

    # Top row: 4 metric cards (CV vs Test, both models)
    for ci, lbl in enumerate(metrics):
        ax = fig.add_subplot(gs[0, ci])
        ax.set_facecolor(PANEL)
        k   = key_map[lbl]
        cvk = cv_map[lbl]
        xv  = cv_xgb[cvk].mean() * 100
        rv  = cv_rf[cvk].mean()  * 100
        vals  = [xv, rv, results[0][k]*100, results[1][k]*100]
        names = ["XGB\n(CV)", "RF\n(CV)", "XGB\n(Test)", "RF\n(Test)"]
        bcs   = [COLORS["flood"], COLORS["drought"],
                 COLORS["normal"], COLORS["drought"]]
        bars  = ax.bar(names, vals, color=bcs, alpha=0.85, edgecolor=BORDER)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.5,
                    f"{v:.1f}%", ha="center", color=TEXT,
                    fontsize=9, fontweight="bold")
        ax.set_ylim(0, 112)
        _ax(ax, lbl)
        ax.set_ylabel("Score (%)")

    # Bottom left/centre: per-class F1
    for ci, r in enumerate(results):
        ax = fig.add_subplot(gs[1, ci])
        pf1 = f1_score(
            np.repeat(np.arange(3), r["cm"].sum(axis=1)),
            np.concatenate([np.repeat(np.arange(3), r["cm"][i])
                            for i in range(3)]),
            average=None, labels=[0, 1, 2],
        )
        bars = ax.bar(CLASSES, pf1 * 100,
                      color=[COLORS[c] for c in CLASSES],
                      alpha=0.85, edgecolor=BORDER)
        for b, v in zip(bars, pf1 * 100):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.5,
                    f"{v:.1f}%", ha="center", color=TEXT,
                    fontsize=10, fontweight="bold")
        ax.set_ylim(0, 112)
        _ax(ax, f"Per-Class F1 — {r['name']}")
        ax.set_ylabel("F1 Score (%)")

    # Bottom right: delta bar (XGB − RF)
    ax_d = fig.add_subplot(gs[1, 2:])
    dlabels = ["AUC-ROC", "F1 Macro", "Accuracy", "Kappa"]
    dkeys   = ["auc", "f1", "acc", "kappa"]
    deltas  = [(results[0][k] - results[1][k]) * 100 for k in dkeys]
    bcs     = [COLORS["normal"] if d >= 0 else COLORS["drought"]
               for d in deltas]
    bars    = ax_d.barh(dlabels, deltas, color=bcs,
                        alpha=0.88, edgecolor=BORDER)
    ax_d.axvline(0, color=SUB, lw=1.2, ls="--")
    for b, d in zip(bars, deltas):
        s = "+" if d >= 0 else ""
        ax_d.text(d + (0.05 if d >= 0 else -0.05),
                  b.get_y() + b.get_height() / 2,
                  f"{s}{d:.2f}%", va="center",
                  ha="left" if d >= 0 else "right",
                  color=TEXT, fontsize=9)
    _ax(ax_d, "Score Delta — XGBoost − RF  (green = XGB wins)")
    ax_d.set_xlabel("Score Difference (%)")

    return _save(fig, "fig8_performance_dashboard.png")


# ── Figure 9: Spatial map — actual vs predicted ───────────────────────────────

def plot_spatial_map(coords_test, y_test, y_pred):
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.patch.set_facecolor(BG)
    fig.suptitle(
        "Odisha Multi-Hazard Classification — Actual vs Predicted\n"
        "(lat 17.8–22.5 °N  ·  lon 81.4–87.5 °E)",
        color=TEXT, fontsize=13, fontweight="bold",
    )
    for ax, labels, title in zip(
        axes,
        [[CLASSES[i] for i in y_test], [CLASSES[i] for i in y_pred]],
        ["Actual Hazard Labels", "XGBoost Predicted Labels"],
    ):
        ax.set_facecolor(PANEL)
        for cls in CLASSES:
            mask = np.array(labels) == cls
            ax.scatter(
                coords_test.loc[mask, "longitude"],
                coords_test.loc[mask, "latitude"],
                c=COLORS[cls], s=12, alpha=0.72,
                label=f"{cls.capitalize()} (n={mask.sum():,})",
                edgecolors="none",
            )
        ax.set_xlim(81.0, 88.0)
        ax.set_ylim(17.5, 23.0)
        ax.set_title(title, color=TEXT, fontsize=11, fontweight="bold")
        ax.set_xlabel("Longitude", color=SUB)
        ax.set_ylabel("Latitude",  color=SUB)
        ax.tick_params(colors=SUB)
        for sp in ax.spines.values():
            sp.set_edgecolor(BORDER)
        ax.legend(facecolor=PANEL, labelcolor=TEXT,
                  edgecolor=BORDER, fontsize=9)
        ax.grid(True, ls="--", alpha=0.2, color=BORDER)
    plt.tight_layout()
    return _save(fig, "fig9_spatial_map.png")


# ── Master call ───────────────────────────────────────────────────────────────

def generate_all(X_train, y_train, y_bal,
                 results, cv_xgb, cv_rf,
                 xgb_model, coords_test, y_test):
    print("\n  [visuals] Generating all 9 figures…")
    plot_class_distribution(y_train, y_bal)
    plot_correlation_heatmap(X_train, y_train)
    plot_confusion_matrices(results)
    plot_roc_curves(results, y_test)
    plot_pr_curves(results, y_test)
    plot_feature_importance(xgb_model)
    plot_cv_results(cv_xgb, cv_rf)
    plot_performance_dashboard(results, cv_xgb, cv_rf)
    plot_spatial_map(coords_test, y_test.values, results[0]["y_pred"])
    print("  [visuals] All figures saved.")
