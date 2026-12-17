"""Entraînement, sauvegarde et chargement du modèle de prédiction de survie.

Le modèle est une forêt aléatoire (``RandomForestClassifier``) dont les
hyperparamètres sont définis dans ``config.py``. Il est enregistré dans le
dossier ``models/`` avec joblib.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from src.config import MODEL_PARAMS, RANDOM_STATE, TEST_SIZE


def split_data(
    features: pd.DataFrame, target: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Sépare les données en un jeu d'entraînement et un jeu de validation.

    La proportion du jeu de validation (``TEST_SIZE``) et la graine
    aléatoire (``RANDOM_STATE``) viennent de ``config.py``.

    Args:
        features: Variables explicatives.
        target: Variable cible ``Survived``.

    Returns:
        Un tuple ``(x_train, x_val, y_train, y_val)``.
    """
    return train_test_split(
        features, target, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )


def train_model(features: pd.DataFrame, target: pd.Series) -> RandomForestClassifier:
    """Entraîne une forêt aléatoire avec les paramètres définis dans la config.

    Args:
        features: Variables explicatives du jeu d'entraînement.
        target: Cible du jeu d'entraînement.

    Returns:
        Le modèle entraîné.
    """
    model = RandomForestClassifier(**MODEL_PARAMS)
    model.fit(features, target)
    return model


def save_model(model: RandomForestClassifier, path: Path) -> None:
    """Sauvegarde le modèle entraîné sur le disque.

    Le dossier de destination est créé s'il n'existe pas.

    Args:
        model: Modèle entraîné à enregistrer.
        path: Chemin du fichier ``.joblib`` à créer.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: Path) -> RandomForestClassifier:
    """Charge un modèle préalablement sauvegardé.

    Args:
        path: Chemin du fichier ``.joblib`` à lire.

    Returns:
        Le modèle tel qu'il a été enregistré.
    """
    return joblib.load(path)
