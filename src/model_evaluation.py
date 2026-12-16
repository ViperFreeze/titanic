"""Calcul des métriques d'évaluation du modèle."""

import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.metrics import accuracy_score, confusion_matrix


def compute_accuracy(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Calcule la proportion de prédictions correctes."""
    return float(accuracy_score(y_true, y_pred))


def compute_confusion_matrix(y_true: pd.Series, y_pred: pd.Series) -> list[list[int]]:
    """Calcule la matrice de confusion (lignes : réel, colonnes : prédit)."""
    return confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()


def evaluate_model(
    model: ClassifierMixin, features: pd.DataFrame, target: pd.Series
) -> dict:
    """Évalue le modèle et retourne ses métriques dans un dictionnaire."""
    predictions = model.predict(features)
    return {
        "accuracy": compute_accuracy(target, predictions),
        "confusion_matrix": compute_confusion_matrix(target, predictions),
    }
