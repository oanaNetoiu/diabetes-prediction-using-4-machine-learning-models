"""
evaluate.py - hyperparameter tuning, metrics, over/underfitting checks,
feature importance and error analysis.
"""
import time

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score, average_precision_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, validation_curve

from . import config

SCORING = {"roc_auc": "roc_auc", "f1": "f1", "recall": "recall", "precision": "precision"}


def cv_splitter():
    return StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)


# ------------------------------------------------------------------ tuning
def tune(name, pipeline, param_grid, X_train, y_train):
    """
    Grid search with stratified 5-fold CV on the TRAINING set only.
    Every combination is scored on ROC-AUC (plus F1/recall/precision for information);
    the combination with the best mean validation ROC-AUC is refit on the whole training set.
    """
    n_comb = int(np.prod([len(v) for v in param_grid.values()]))
    print(f"  tuning {name}: {n_comb} combinations x {config.CV_FOLDS} folds ...", flush=True)
    t0 = time.time()
    search = GridSearchCV(
        pipeline, param_grid,
        scoring=SCORING, refit=config.TUNING_METRIC,
        cv=cv_splitter(), n_jobs=config.N_JOBS, return_train_score=True,
    )
    search.fit(X_train, y_train)
    elapsed = time.time() - t0

    i = search.best_index_
    r = search.cv_results_
    summary = {
        "model": name,
        "best_params": {k.replace("model__", ""): (v.item() if hasattr(v, "item") else v)
                        for k, v in search.best_params_.items()},
        "cv_roc_auc_mean": r["mean_test_roc_auc"][i],
        "cv_roc_auc_std": r["std_test_roc_auc"][i],
        "cv_f1_mean": r["mean_test_f1"][i],
        "cv_recall_mean": r["mean_test_recall"][i],
        "cv_precision_mean": r["mean_test_precision"][i],
        "train_roc_auc_in_cv": r["mean_train_roc_auc"][i],
        "tuning_seconds": elapsed,
    }
    print(f"    best {summary['best_params']}  CV ROC-AUC = "
          f"{summary['cv_roc_auc_mean']:.3f} ± {summary['cv_roc_auc_std']:.3f}  ({elapsed:.0f}s)", flush=True)
    return search.best_estimator_, summary, pd.DataFrame(r)


# ------------------------------------------------------------------ metrics
def metrics(y_true, proba, threshold=config.THRESHOLD):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "specificity": tn / (tn + fp),
        "f1": f1_score(y_true, pred),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }


def evaluate(models, X_train, y_train, X_test, y_test):
    """Train vs test metrics for every fitted model + the test probabilities."""
    rows, probas = [], {}
    for name, model in models.items():
        p_train = model.predict_proba(X_train)[:, 1]
        p_test = model.predict_proba(X_test)[:, 1]
        probas[name] = p_test
        for split_name, y, p in [("train", y_train, p_train), ("test", y_test, p_test)]:
            rows.append({"model": name, "split": split_name, **metrics(y, p)})
    return pd.DataFrame(rows), probas


def dummy_baseline(y_test):
    """What you get by always predicting 'no diabetes' - shows why accuracy is misleading."""
    return {"accuracy_always_no": float((y_test == 0).mean()), "recall_always_no": 0.0}


# ------------------------------------------------------------------ over/underfitting
def tree_depth_curve(pipeline, X_train, y_train, depths):
    """Train vs validation ROC-AUC for a decision tree as max_depth grows (classic over/underfitting plot)."""
    train_scores, val_scores = validation_curve(
        pipeline, X_train, y_train,
        param_name="model__max_depth", param_range=depths,
        scoring="roc_auc", cv=cv_splitter(), n_jobs=config.N_JOBS,
    )
    return pd.DataFrame({
        "max_depth": [str(d) for d in depths],
        "train_auc": train_scores.mean(axis=1),
        "val_auc": val_scores.mean(axis=1),
        "val_auc_std": val_scores.std(axis=1),
    })


# ------------------------------------------------------------------ feature importance
def permutation_importances(models, X_test, y_test, sample=None):
    """
    Permutation importance = how much the test ROC-AUC drops when one feature's
    values are randomly shuffled. It works the same way for all four models,
    so their rankings can be compared directly.
    """
    if sample and len(X_test) > sample:
        idx = X_test.sample(sample, random_state=config.RANDOM_STATE).index
        X_test, y_test = X_test.loc[idx], y_test.loc[idx]
    out = {}
    for name, model in models.items():
        print(f"  permutation importance: {name}", flush=True)
        r = permutation_importance(
            model, X_test, y_test, scoring="roc_auc",
            n_repeats=config.PERM_IMPORTANCE_REPEATS,
            random_state=config.RANDOM_STATE, n_jobs=config.N_JOBS,
        )
        out[name] = r.importances_mean
    return pd.DataFrame(out, index=X_test.columns)


def logistic_coefficients(lr_pipeline, feature_names):
    """Coefficients of the scaled logistic regression: sign = direction, size = strength."""
    coefs = lr_pipeline.named_steps["model"].coef_[0]
    return (pd.Series(coefs, index=feature_names)
            .sort_values(key=np.abs, ascending=False)
            .rename("coefficient"))


# ------------------------------------------------------------------ error analysis
def error_analysis(X_test, y_test, probas, best_name, key_features):
    """
    1) For the best model: average profile of TP / FN / FP / TN -> what do missed cases look like?
    2) For all models: how many test people are misclassified by ALL four models (the 'hard' cases)?
    """
    pred = (probas[best_name] >= config.THRESHOLD).astype(int)
    y = y_test.to_numpy()
    group = np.select(
        [(y == 1) & (pred == 1), (y == 1) & (pred == 0), (y == 0) & (pred == 1), (y == 0) & (pred == 0)],
        ["TP (caught)", "FN (missed)", "FP (false alarm)", "TN (correct no)"],
        default="",
    )
    profile = X_test[key_features].assign(group=group).groupby("group").mean().round(2)
    profile["count"] = pd.Series(group).value_counts()
    profile = profile.loc[["TP (caught)", "FN (missed)", "FP (false alarm)", "TN (correct no)"]]

    wrong = pd.DataFrame({n: ((p >= config.THRESHOLD).astype(int) != y) for n, p in probas.items()})
    n_wrong = wrong.sum(axis=1)
    overlap = {
        "test_size": len(y),
        "wrong_by_all_models": int((n_wrong == len(probas)).sum()),
        "wrong_by_none": int((n_wrong == 0).sum()),
        "missed_positives_by_all_models": int(((n_wrong == len(probas)) & (y == 1)).sum()),
        "positives_total": int(y.sum()),
    }
    return profile, overlap


def recall_by_group(X_test, y_test, proba, column):
    """Recall of the best model inside each value of one feature (e.g. age group)."""
    pred = (proba >= config.THRESHOLD).astype(int)
    df = pd.DataFrame({"g": X_test[column].to_numpy(), "y": y_test.to_numpy(), "p": pred})
    pos = df[df.y == 1]
    return pos.groupby("g").agg(recall=("p", "mean"), positives=("p", "size")).reset_index()
