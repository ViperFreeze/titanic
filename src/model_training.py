"""Entraînement, sauvegarde et chargement du modèle de prédiction de survie."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from src.config import MODEL_PARAMS, RANDOM_STATE, TEST_SIZE


def split_data(
    features: pd.DataFrame, target: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Sépare les données en un jeu d'entraînement et un jeu de validation."""
    return train_test_split(
        features, target, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )


def train_model(features: pd.DataFrame, target: pd.Series) -> RandomForestClassifier:
    """Entraîne une forêt aléatoire avec les paramètres définis dans la config."""
    model = RandomForestClassifier(**MODEL_PARAMS)
    model.fit(features, target)
    return model


def save_model(model: RandomForestClassifier, path: Path) -> None:
    """Sauvegarde le modèle entraîné sur le disque."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: Path) -> RandomForestClassifier:
    """Charge un modèle préalablement sauvegardé."""
    return joblib.load(path)
