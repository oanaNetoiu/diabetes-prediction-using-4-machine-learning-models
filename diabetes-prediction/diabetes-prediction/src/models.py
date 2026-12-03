"""
models.py - the four models, each wrapped in a scikit-learn Pipeline,
plus the hyperparameter grid that GridSearchCV will search.

Class imbalance: only ~16% of BRFSS respondents are positive. If we do nothing,
the models learn to say "no diabetes" almost always (high accuracy, terrible recall).
So every model is told to give both classes equal total weight:
  - LogisticRegression / DecisionTree / RandomForest: class_weight="balanced"
  - GaussianNB: priors=[0.5, 0.5] (same effect for Naive Bayes)
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from . import config


def _pipeline(model, scale=False, impute=False):
    steps = []
    if impute:
        steps.append(("imputer", SimpleImputer(strategy="median")))
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


def get_models(dataset="brfss"):
    """
    Returns {name: (pipeline, param_grid)}.
    Parameter names start with "model__" because the model is the
    step called "model" inside the pipeline.
    """
    impute = dataset == "pima"     # only Pima has missing values
    rs = config.RANDOM_STATE

    if dataset == "brfss":
        tree_depths = [4, 6, 8, 10, 12, 15]
        tree_leaves = [1, 50, 200]
        rf_grid = {
            "model__max_depth": [10, 14, 18],
            "model__min_samples_leaf": [5, 20],
            "model__max_features": ["sqrt"],
        }
        rf_trees = 100
        rf_max_samples = 0.3  # each tree sees a 30% bootstrap sample -> much faster on 200k rows
    else:  # pima is tiny -> smaller leaves make sense
        tree_depths = [2, 3, 4, 5, 6, 8]
        tree_leaves = [1, 5, 10, 20]
        rf_grid = {
            "model__max_depth": [3, 5, 8, None],
            "model__min_samples_leaf": [1, 5, 10],
            "model__max_features": ["sqrt", 0.5],
        }
        rf_trees = 300
        rf_max_samples = None

    models = {
        "Logistic Regression": (
            _pipeline(LogisticRegression(class_weight="balanced", max_iter=2000), scale=True, impute=impute),
            {"model__C": [0.0001, 0.001, 0.01, 0.1, 1, 10]},     # C = 1 / regularisation strength
        ),
        "Naive Bayes": (
            _pipeline(GaussianNB(priors=[0.5, 0.5]), impute=impute),
            {"model__var_smoothing": np.logspace(-9, -1, 9)},
        ),
        "Decision Tree": (
            _pipeline(DecisionTreeClassifier(class_weight="balanced", random_state=rs), impute=impute),
            {
                "model__max_depth": tree_depths,
                "model__min_samples_leaf": tree_leaves,
                "model__criterion": ["gini", "entropy"],
            },
        ),
        "Random Forest": (
            _pipeline(
                RandomForestClassifier(
                    n_estimators=rf_trees,
                    class_weight="balanced",
                    max_samples=rf_max_samples,
                    random_state=rs,
                    n_jobs=1,  # parallelism is done by GridSearchCV instead (avoids nested parallel jobs)
                ),
                impute=impute,
            ),
            rf_grid,
        ),
    }
    return models
