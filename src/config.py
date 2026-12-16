"""Paramètres de configuration du projet Titanic.

Les chemins sont construits à partir de la racine du dépôt : le projet
fonctionne donc partout (en local, sur Codespaces, sur GitHub Actions).
"""

from pathlib import Path

# Chemins
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
MODEL_PATH = MODELS_DIR / "random_forest.joblib"
REPORT_PATH = REPORTS_DIR / "index.html"

# Données
TARGET = "Survived"
FEATURES = ["Pclass", "Sex", "SibSp", "Parch"]

# Modèle (hyperparamètres repris du notebook Titanic Tutorial)
RANDOM_STATE = 1
TEST_SIZE = 0.2
MODEL_PARAMS = {
    "n_estimators": 100,
    "max_depth": 5,
    "random_state": RANDOM_STATE,
}
