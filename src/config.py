"""Configuration constants for the EEG eyes open/closed classification pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "dataset_1471.csv"
TEST_DATA_PATH = PROJECT_ROOT / "data" / "test_data.csv"
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
MODELS_DIR = PROJECT_ROOT / "models"
ICA_FILENAME = "ica-ica.fif"
METADATA_FILENAME = "metadata.json"

CHANNELS = [
    "AF3",
    "F7",
    "F3",
    "FC5",
    "T7",
    "P7",
    "O1",
    "O2",
    "P8",
    "T8",
    "FC6",
    "F4",
    "F8",
    "AF4",
]
RAW_V_COLUMNS = [f"V{i}" for i in range(1, 15)]

FS = 128
WINDOW_SIZE = 128
STEP_SIZE = 64
GUARD_SIZE = 32
BLOCK_SIZE = 8

ICA_N_COMPONENTS = 13
ICA_EXCLUDE = [0, 1, 2, 3, 4, 5, 6]
HIGHPASS_FREQ = 0.5
HIGHPASS_ORDER = 4
ALPHA_BAND = (8.0, 12.0)

LASSO_K = 20
LASSO_C = 0.3
LASSO_REPEATS = 10
RANDOM_STATE = 42

MODEL_NAMES = ["logreg", "svm", "knn", "tree", "rf", "hgb"]
MODEL_TITLES = {
    "logreg": "Logistic Regression",
    "svm": "SVM (RBF)",
    "knn": "k-NN",
    "tree": "Decision Tree",
    "rf": "Random Forest",
    "hgb": "Histogram Gradient Boosting",
}
CLASS_LABELS = {0: "open", 1: "closed"}

SEARCH_SPACES = {
    "logreg": {"C": (0.001, 100, "log")},
    "svm": {"C": (0.01, 100, "log"), "gamma": (0.0001, 1, "log")},
    "knn": {"n_neighbors": (3, 31, "int")},
    "tree": {"max_depth": (1, 10, "int"), "min_samples_leaf": (1, 20, "int")},
    "rf": {"max_features": (1, 18, "int"), "min_samples_leaf": (1, 10, "int")},
    "hgb": {
        "learning_rate": (0.01, 0.3, "log"),
        "max_iter": (50, 500, "int"),
        "max_depth": (2, 8, "int"),
    },
}
