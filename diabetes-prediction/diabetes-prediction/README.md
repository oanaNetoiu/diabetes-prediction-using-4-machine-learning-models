# Predicting diabetes from health and lifestyle indicators

Binary classification: given a person's health and lifestyle indicators, predict whether
they have **diabetes or prediabetes**. Four models are compared — Logistic Regression,
Naive Bayes, Decision Tree and Random Forest — on the CDC BRFSS 2015 survey (main dataset),
and the conclusions are checked on the Pima Indians Diabetes dataset.

## Project structure

```
diabetes-prediction/
├── data/
│   ├── diabetes_012_health_indicators_BRFSS2015.csv   # main dataset (253,680 rows)
│   └── pima-indians-diabetes.csv                       # check dataset (768 rows)
├── src/
│   ├── __init__.py      # empty, makes src a package
│   ├── config.py        # all settings: paths, seed, test size, CV folds, colours
│   ├── data.py          # loading, cleaning, target creation, stratified split
│   ├── models.py        # the 4 pipelines + their hyperparameter grids
│   ├── evaluate.py      # GridSearchCV tuning, metrics, overfitting, importance, errors
│   └── plots.py         # every figure
├── results/             # created automatically: tables (CSV/JSON) + figures (PNG)
├── main.py              # runs everything
├── requirements.txt
└── README.md
|__diabetes_prediction.ipynb

```

## How to run it (VS Code)

1. Open the `diabetes-prediction` folder in VS Code (**File → Open Folder**).
2. Open a terminal (**Terminal → New Terminal**) and create a virtual environment:
   - Windows: `python -m venv .venv` then `.venv\Scripts\activate`
   - macOS/Linux: `python3 -m venv .venv` then `source .venv/bin/activate`
3. Choose the interpreter: **Ctrl+Shift+P → Python: Select Interpreter → .venv**.
4. Install the libraries: `pip install -r requirements.txt`
5. Quick test (about 1–2 min): `python main.py --fast`
6. Full run: `python main.py` (BRFSS takes about 10–20 min, depending on your CPU; Pima takes under a minute)
   - Only one dataset: `python main.py --dataset brfss` or `python main.py --dataset pima`

## Pipeline (what the code does)

1. **Load and clean.** BRFSS has no missing values. Its target is built from the 3-class
   file (`Diabetes_012 > 0` → 1), because the ready-made "binary" Kaggle file labels the
   4,631 prediabetes cases as 0. In Pima, zeros in Glucose/BloodPressure/SkinThickness/Insulin/BMI
   are impossible values, so they become missing and are median-imputed inside the pipeline.
2. **Split.** Stratified 80/20 train/test split (seed 42). The test set is never used for tuning.
3. **Class imbalance (about 16% positives).** `class_weight="balanced"` (LR, DT, RF) and
   `priors=[0.5, 0.5]` (NB).
4. **Tuning.** `GridSearchCV` with stratified 5-fold CV on the training set. The metric that
   picks the best hyperparameters is ROC-AUC; F1, recall and precision are also recorded.
5. **Evaluation** on the held-out test set: accuracy, precision, recall, specificity, F1,
   ROC-AUC and PR-AUC, plus confusion matrices and ROC/PR curves.
6. **Over/underfitting.** Train vs test ROC-AUC for every model, plus a validation curve
   of decision-tree depth.
7. **Feature importance.** Permutation importance (the same method for all four models)
   and the logistic-regression coefficients.
8. **Error analysis.** The average profile of caught vs missed cases, the cases that all models
   get wrong, and recall by age group.
9. **Best model.** Chosen by mean CV ROC-AUC (validation data, not test), then checked
   for recall and the train–test gap.

## Outputs (results/brfss and results/pima)

| file | content |
|---|---|
| `tuning_summary.csv` | best hyperparameters + CV scores for each model |
| `metrics_train_test.csv` | all metrics on train and test |
| `permutation_importance.csv`, `logistic_coefficients.csv` | feature importance |
| `error_profile_best_model.csv` | mean features of TP / FN / FP / TN |
| `decision_tree_depth_curve.csv` | data of the over/underfitting curve |
| `summary.json` | dataset info, best model, error overlap, top features |
| `figures/*.png` | all plots used in the presentation |
