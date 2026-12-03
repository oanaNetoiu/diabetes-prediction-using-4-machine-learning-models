"""
main.py - runs the whole project end to end.

    python main.py                  # both datasets (BRFSS main + Pima check)
    python main.py --dataset brfss  # only the main dataset
    python main.py --dataset pima   # only the Pima check (runs in seconds)
    python main.py --fast           # quick test run on a 30k-row BRFSS sample

All outputs go to results/<dataset>/ (tables as CSV/JSON, figures as PNG).
"""
import argparse
import json
import time

import pandas as pd

from src import config, data, evaluate, models, plots

AGE_LABELS = ["18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54",
              "55-59", "60-64", "65-69", "70-74", "75-79", "80+"]


def run(dataset, fast=False):
    t_start = time.time()
    out = config.RESULTS_DIR / dataset
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n================ {dataset.upper()} ================")

    # 1. load + clean ------------------------------------------------------
    if dataset == "brfss":
        X, y, info = data.load_brfss()
        if fast:
            X = X.sample(30_000, random_state=config.RANDOM_STATE)
            y = y.loc[X.index]
            info["fast_mode_rows"] = len(X)
        eda_features = ["GenHlth", "HighBP", "BMI", "Age", "HighChol", "DiffWalk",
                        "HeartDiseaseorAttack", "PhysActivity", "Income"]
        key_features = ["GenHlth", "HighBP", "HighChol", "BMI", "Age", "DiffWalk", "PhysHlth", "Income"]
    else:
        X, y, info = data.load_pima()
        eda_features = ["Glucose", "BMI", "Age", "Pregnancies", "DiabetesPedigreeFunction", "BloodPressure"]
        key_features = ["Glucose", "BMI", "Age", "Pregnancies", "Insulin", "DiabetesPedigreeFunction"]
    print("data:", info)

    plots.class_balance(y, fig_dir / "01_class_balance.png")
    plots.target_rate_by_feature(X.fillna(X.median()), y, eda_features, fig_dir / "02_target_rate_by_feature.png")

    # 2. split ---------------------------------------------------------------
    X_train, X_test, y_train, y_test = data.split(X, y)
    info.update(train_rows=len(X_train), test_rows=len(X_test))
    print(f"train: {len(X_train):,} rows | test: {len(X_test):,} rows | positives in test: {y_test.mean():.1%}")

    # 3. tune every model with stratified 5-fold CV on the training set -------
    fitted, summaries, cv_tables = {}, [], {}
    for name, (pipe, grid) in models.get_models(dataset).items():
        best, summary, cv_table = evaluate.tune(name, pipe, grid, X_train, y_train)
        fitted[name], cv_tables[name] = best, cv_table
        summaries.append(summary)
        cv_table.to_csv(out / f"cv_results_{name.replace(' ', '_').lower()}.csv", index=False)
    tuning = pd.DataFrame(summaries)
    tuning.to_csv(out / "tuning_summary.csv", index=False)

    # 4. evaluate on train and on the held-out test set -----------------------
    metrics_df, probas = evaluate.evaluate(fitted, X_train, y_train, X_test, y_test)
    metrics_df.round(4).to_csv(out / "metrics_train_test.csv", index=False)
    test_df = metrics_df[metrics_df.split == "test"].reset_index(drop=True)
    print("\nTEST SET\n", test_df[["model", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]]
          .round(3).to_string(index=False))

    plots.metric_bars(test_df, fig_dir / "03_test_metrics.png")
    plots.roc_pr_curves(y_test, probas, fig_dir / "04_roc_pr_curves.png")
    plots.confusion_matrices(y_test, probas, fig_dir / "05_confusion_matrices.png")
    plots.train_vs_test(metrics_df, fig_dir / "06_train_vs_test_auc.png")

    # 5. over/underfitting: decision tree depth curve -------------------------
    dt_pipe = models.get_models(dataset)["Decision Tree"][0]
    depths = [1, 2, 3, 4, 6, 8, 10, 12, 15, 20, None] if dataset == "brfss" else [1, 2, 3, 4, 5, 6, 8, 10, None]
    curve = evaluate.tree_depth_curve(dt_pipe, X_train, y_train, depths)
    curve.to_csv(out / "decision_tree_depth_curve.csv", index=False)
    plots.depth_curve(curve, fig_dir / "07_tree_depth_curve.png")

    # 6. choose the best model -------------------------------------------------
    # Criterion: highest mean CV ROC-AUC (decided on validation data, NOT on the test set),
    # then we check its recall and its train-test gap.
    best_name = tuning.sort_values("cv_roc_auc_mean", ascending=False).iloc[0]["model"]
    print(f"\nbest model by CV ROC-AUC: {best_name}")

    # 7. feature importance ----------------------------------------------------
    imp = evaluate.permutation_importances(fitted, X_test, y_test, sample=config.PERM_IMPORTANCE_SAMPLE)
    imp.round(5).to_csv(out / "permutation_importance.csv")
    plots.importance_bars(imp, fig_dir / "08_feature_importance.png", top=10 if dataset == "brfss" else 8)
    coef = evaluate.logistic_coefficients(fitted["Logistic Regression"], X.columns)
    coef.round(4).to_csv(out / "logistic_coefficients.csv")
    plots.coefficients(coef, fig_dir / "09_logreg_coefficients.png", top=12 if dataset == "brfss" else 8)

    # 8. error analysis --------------------------------------------------------
    profile, overlap = evaluate.error_analysis(X_test, y_test, probas, best_name, key_features)
    profile.to_csv(out / "error_profile_best_model.csv")
    print("\nERROR PROFILE (best model)\n", profile.to_string())
    print("overlap:", overlap)
    if dataset == "brfss":
        by_age = evaluate.recall_by_group(X_test, y_test, probas[best_name], "Age")
        by_age.to_csv(out / "recall_by_age.csv", index=False)
        plots.recall_by_age(by_age, fig_dir / "10_recall_by_age.png",
                            labels=[AGE_LABELS[int(g) - 1] for g in by_age["g"]])

    # 9. save a summary ----------------------------------------------------------
    summary = {
        "dataset": dataset, "data_info": info, "best_model": best_name,
        "baseline_always_no": evaluate.dummy_baseline(y_test),
        "best_params": {r["model"]: r["best_params"] for r in summaries},
        "error_overlap": overlap,
        "top_features_avg_permutation": imp.mean(axis=1).sort_values(ascending=False).head(8).round(4).to_dict(),
        "runtime_seconds": round(time.time() - t_start),
    }
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\ndone in {summary['runtime_seconds']}s -> results in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["brfss", "pima", "all"], default="all")
    parser.add_argument("--fast", action="store_true", help="quick test on a 30k-row BRFSS sample")
    args = parser.parse_args()
    for ds in (["brfss", "pima"] if args.dataset == "all" else [args.dataset]):
        run(ds, fast=args.fast)
