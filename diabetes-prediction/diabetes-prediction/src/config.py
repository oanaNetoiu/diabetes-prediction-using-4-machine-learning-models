"""
config.py - every setting of the project lives here, so you can change it in one place.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"

BRFSS_FILE = DATA_DIR / "diabetes_012_health_indicators_BRFSS2015.csv"
PIMA_FILE = DATA_DIR / "pima-indians-diabetes.csv"

# ---------------------------------------------------------------- experiment settings
RANDOM_STATE = 42      # fixed seed -> the same split and the same results every run
TEST_SIZE = 0.20       # 20% of the data is kept aside as the held-out test set
CV_FOLDS = 5           # stratified 5-fold cross-validation for hyperparameter tuning
TUNING_METRIC = "roc_auc"   # metric that GridSearchCV maximises
THRESHOLD = 0.5        # probability above which we predict "diabetes"
N_JOBS = -1            # use all CPU cores

# Permutation importance is slow on 50k test rows, so we use a random sample of the test set.
PERM_IMPORTANCE_SAMPLE = 15_000
PERM_IMPORTANCE_REPEATS = 5

# ---------------------------------------------------------------- BRFSS (main dataset)
BRFSS_TARGET_RAW = "Diabetes_012"  # 0 = no diabetes, 1 = prediabetes, 2 = diabetes
TARGET = "Diabetes"                # our binary target: 1 = prediabetes OR diabetes

BRFSS_FEATURES = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
    "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income",
]

# ---------------------------------------------------------------- Pima (second dataset)
PIMA_COLUMNS = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome",
]
PIMA_TARGET = "Outcome"
# In Pima a value of 0 in these columns is physically impossible -> it means "missing"
PIMA_ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

# ---------------------------------------------------------------- plotting
MODEL_COLORS = {                      # one fixed colour per model, used in every figure
    "Logistic Regression": "#257de0",
    "Naive Bayes": "#f47230",
    "Decision Tree": "#00b894",
    "Random Forest": "#f2a600",
}
