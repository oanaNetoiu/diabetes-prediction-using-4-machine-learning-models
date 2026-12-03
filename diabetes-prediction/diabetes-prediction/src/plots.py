"""
plots.py - all figures. Every figure is saved as PNG in results/<dataset>/figures/.
"""
import matplotlib
matplotlib.use("Agg")  # save files without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix

from . import config

TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
POS_COLOR = "#ec4647"   # diabetes
NEG_COLOR = "#257de0"   # no diabetes

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False,
})


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def class_balance(y, path, labels=("No diabetes", "Diabetes / prediabetes")):
    counts = y.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 3.6))
    bars = ax.bar(labels, counts.values, color=[NEG_COLOR, POS_COLOR], width=0.55)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}\n({v / counts.sum():.1%})",
                ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("people")
    ax.set_ylim(0, counts.max() * 1.25)
    ax.set_title("Class balance")
    ax.grid(axis="x", visible=False)
    _save(fig, path)


def target_rate_by_feature(X, y, features, path, ncols=3):
    """Share of diabetics for every value of a feature - quick look at which features matter."""
    nrows = int(np.ceil(len(features) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.0 * nrows))
    for ax, f in zip(np.ravel(axes), features):
        col = X[f]
        if col.nunique() > 15:      # continuous -> bin it
            col = pd.cut(col, bins=[0, 18.5, 25, 30, 35, 40, 100],
                         labels=["<18.5", "18-25", "25-30", "30-35", "35-40", "40+"]) if f == "BMI" \
                else pd.qcut(col, 6, duplicates="drop")
        rate = y.groupby(col, observed=True).mean()
        labels = [str(int(v)) if isinstance(v, float) and float(v).is_integer() else str(v) for v in rate.index]
        ax.bar(labels, rate.values, color=POS_COLOR, width=0.6)
        ax.axhline(y.mean(), color=MUTED, ls="--", lw=1)
        ax.set_title(f, fontsize=11)
        ax.set_ylim(0, max(0.6, rate.max() * 1.1))
        ax.tick_params(axis="x", labelsize=8, rotation=0)
        ax.grid(axis="x", visible=False)
    for ax in np.ravel(axes)[len(features):]:
        ax.set_visible(False)
    fig.suptitle("Share of people with diabetes/prediabetes for each feature value (dashed = overall rate)",
                 fontsize=12)
    fig.tight_layout()
    _save(fig, path)


def metric_bars(test_df, path, metrics=("recall", "precision", "f1", "roc_auc")):
    names = test_df["model"].tolist()
    x = np.arange(len(metrics))
    w = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(8.5, 4))
    for i, n in enumerate(names):
        vals = test_df.loc[test_df.model == n, list(metrics)].values[0]
        bars = ax.bar(x + (i - (len(names) - 1) / 2) * w, vals, w * 0.92,
                      color=config.MODEL_COLORS[n], label=n)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(x, [m.upper() if m == "f1" else m.replace("_", "-").upper() if m == "roc_auc" else m.capitalize()
                      for m in metrics])
    ax.set_ylim(0, 1.05)
    ax.set_title("Test-set metrics (threshold 0.5)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    ax.grid(axis="x", visible=False)
    _save(fig, path)


def roc_pr_curves(y_test, probas, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))
    for n, p in probas.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        prec, rec, _ = precision_recall_curve(y_test, p)
        c = config.MODEL_COLORS[n]
        a1.plot(fpr, tpr, color=c, lw=2, label=n)
        a2.plot(rec, prec, color=c, lw=2, label=n)
    a1.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1)
    a1.set(xlabel="False positive rate", ylabel="True positive rate (recall)", title="ROC curve")
    a2.axhline(y_test.mean(), color=MUTED, ls="--", lw=1)
    a2.set(xlabel="Recall", ylabel="Precision", title="Precision–recall curve")
    a1.legend(loc="lower right")
    _save(fig, path)


def confusion_matrices(y_test, probas, path):
    n = len(probas)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.6))
    for ax, (name, p) in zip(np.atleast_1d(axes), probas.items()):
        cm = confusion_matrix(y_test, (p >= config.THRESHOLD).astype(int))
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v:,}", ha="center", va="center",
                    color="white" if v > cm.max() / 2 else TEXT, fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1], ["pred: no", "pred: yes"])
        ax.set_yticks([0, 1], ["true: no", "true: yes"])
        ax.set_title(name, fontsize=11)
        ax.grid(False)
    fig.tight_layout()
    _save(fig, path)


def train_vs_test(metrics_df, path, metric="roc_auc"):
    """Gap between train and test score = overfitting; both low = underfitting."""
    piv = metrics_df.pivot(index="model", columns="split", values=metric).loc[metrics_df.model.unique()]
    x = np.arange(len(piv))
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.bar(x - 0.18, piv["train"], 0.34, color="#9ec5f0", label="train")
    ax.bar(x + 0.18, piv["test"], 0.34, color=NEG_COLOR, label="test")
    for i, (tr, te) in enumerate(zip(piv["train"], piv["test"])):
        ax.text(i - 0.18, tr + 0.005, f"{tr:.3f}", ha="center", fontsize=9)
        ax.text(i + 0.18, te + 0.005, f"{te:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x, piv.index)
    lo = max(0, piv.values.min() - 0.08)
    ax.set_ylim(lo, min(1.0, piv.values.max() + 0.04))
    ax.set_ylabel(metric.replace("_", "-").upper())
    ax.set_title(f"Train vs test {metric.replace('_', '-').upper()} (gap = overfitting)")
    ax.legend(loc="upper left", ncol=2)
    ax.grid(axis="x", visible=False)
    _save(fig, path)


def depth_curve(curve_df, path, best_depth=None):
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    x = np.arange(len(curve_df))
    ax.plot(x, curve_df.train_auc, "-o", color="#9ec5f0", lw=2, ms=6, label="train (CV folds)")
    ax.plot(x, curve_df.val_auc, "-o", color=NEG_COLOR, lw=2, ms=6, label="validation (CV folds)")
    ax.fill_between(x, curve_df.val_auc - curve_df.val_auc_std, curve_df.val_auc + curve_df.val_auc_std,
                    color=NEG_COLOR, alpha=0.15, lw=0)
    best = int(np.argmax(curve_df.val_auc))
    ax.annotate("best validation", (x[best], curve_df.val_auc[best]), xytext=(0, -28),
                textcoords="offset points", ha="center", fontsize=9, color=MUTED,
                arrowprops=dict(arrowstyle="-", color=MUTED))
    ax.text(0.02, 0.5, "← underfitting", transform=ax.transAxes, color=MUTED, fontsize=9)
    ax.text(0.98, 0.5, "overfitting →", transform=ax.transAxes, color=MUTED, fontsize=9, ha="right")
    ax.set_xticks(x, curve_df.max_depth)
    ax.set(xlabel="Decision tree max_depth", ylabel="ROC-AUC", title="Decision tree: model complexity vs score")
    ax.legend(loc="upper left")
    _save(fig, path)


def importance_bars(imp_df, path, top=10):
    """Permutation importance of each model, top features by average importance."""
    order = imp_df.mean(axis=1).sort_values(ascending=False).index[:top]
    sub = imp_df.loc[order]
    y = np.arange(len(sub))
    h = 0.8 / sub.shape[1]
    fig, ax = plt.subplots(figsize=(8, 0.45 * top + 1.4))
    for i, n in enumerate(sub.columns):
        ax.barh(y + (i - (sub.shape[1] - 1) / 2) * h, sub[n], h * 0.9, color=config.MODEL_COLORS[n], label=n)
    ax.set_yticks(y, sub.index)
    ax.invert_yaxis()
    ax.set_xlabel("drop in test ROC-AUC when the feature is shuffled")
    ax.set_title(f"Top {top} features (permutation importance)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def coefficients(coef, path, top=12):
    s = coef.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.4 * top + 1.2))
    ax.barh(s.index, s.values, color=[POS_COLOR if v > 0 else NEG_COLOR for v in s.values], height=0.6)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_title("Logistic regression coefficients (standardised features)")
    ax.set_xlabel("← lowers risk        raises risk →")
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def recall_by_age(df, path, labels=None):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    xl = labels if labels is not None else df["g"].astype(int).astype(str)
    ax.bar(xl, df["recall"], color=POS_COLOR, width=0.6)
    ax.set_ylim(0, 1)
    ax.set_ylabel("recall")
    ax.set_xlabel("age group")
    ax.set_title("Best model: share of real cases caught, by age group")
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="x", visible=False)
    _save(fig, path)
