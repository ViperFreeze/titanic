"""Calcul des métriques d'évaluation du modèle.

Les métriques calculées (accuracy et matrice de confusion) sont celles
affichées dans le rapport HTML publié sur GitHub Pages.
"""

import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.metrics import accuracy_score, confusion_matrix


def compute_accuracy(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Calcule la proportion de prédictions correctes.

    Args:
        y_true: Valeurs réelles de la cible.
        y_pred: Valeurs prédites par le modèle.

    Returns:
        L'accuracy, comprise entre 0 et 1.
    """
    return float(accuracy_score(y_true, y_pred))


def compute_confusion_matrix(y_true: pd.Series, y_pred: pd.Series) -> list[list[int]]:
    """Calcule la matrice de confusion (lignes : réel, colonnes : prédit).

    L'ordre des classes est fixé à 0 (décédé) puis 1 (survivant), pour que
    la matrice garde toujours la même forme.

    Args:
        y_true: Valeurs réelles de la cible.
        y_pred: Valeurs prédites par le modèle.

    Returns:
        La matrice 2 x 2 sous forme de liste de listes.
    """
    return confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()


def evaluate_model(
    model: ClassifierMixin, features: pd.DataFrame, target: pd.Series
) -> dict:
    """Évalue le modèle et retourne ses métriques dans un dictionnaire.

    Args:
        model: Modèle entraîné qui possède une méthode ``predict``.
        features: Variables explicatives du jeu de validation.
        target: Cible du jeu de validation.

    Returns:
        Un dictionnaire avec les clés ``accuracy`` et ``confusion_matrix``.
    """
    predictions = model.predict(features)
    return {
        "accuracy": compute_accuracy(target, predictions),
        "confusion_matrix": compute_confusion_matrix(target, predictions),
    }
