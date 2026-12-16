"""Tests des métriques d'évaluation du modèle."""

import pandas as pd

from src.model_evaluation import (
    compute_accuracy,
    compute_confusion_matrix,
    evaluate_model,
)


class DummyClassifier:
    """Classifieur déterministe utilisé pour tester evaluate_model."""

    def predict(self, features):
        """Retourne des prédictions connues à l'avance."""
        return [1, 0, 1, 0]


def test_compute_accuracy():
    """Calcule correctement la proportion de prédictions exactes."""
    y_true = pd.Series([1, 0, 1, 1])
    y_pred = pd.Series([1, 0, 0, 1])

    assert compute_accuracy(y_true, y_pred) == 0.75


def test_compute_confusion_matrix():
    """Construit la matrice avec les classes 0 et 1."""
    y_true = pd.Series([0, 0, 1, 1])
    y_pred = pd.Series([0, 1, 1, 1])

    assert compute_confusion_matrix(y_true, y_pred) == [[1, 1], [0, 2]]


def test_evaluate_model_returns_expected_metrics():
    """Vérifie le résultat global de l'évaluation."""
    features = pd.DataFrame({"feature": [10, 20, 30, 40]})
    target = pd.Series([1, 0, 0, 0])

    result = evaluate_model(DummyClassifier(), features, target)

    assert result["accuracy"] == 0.75
    assert result["confusion_matrix"] == [[2, 1], [0, 1]]
