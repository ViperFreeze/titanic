"""Tests de l'entraînement et de la sauvegarde du modèle."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.model_training import (
    load_model,
    save_model,
    split_data,
    train_model,
)


def sample_features_and_target():
    """Construit des données simples pour entraîner un classifieur."""
    features = pd.DataFrame(
        {
            "Pclass": [1, 2, 3, 1, 2, 3, 1, 2, 3, 1],
            "Sex_female": [1, 0, 0, 1, 0, 0, 1, 0, 0, 1],
            "Sex_male": [0, 1, 1, 0, 1, 1, 0, 1, 1, 0],
            "SibSp": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            "Parch": [0, 0, 1, 0, 1, 0, 0, 1, 0, 0],
        }
    )
    target = pd.Series([1, 0, 0, 1, 0, 0, 1, 0, 0, 1], name="Survived")
    return features, target


def test_split_data_preserves_all_rows():
    """Vérifie que le découpage conserve toutes les observations."""
    features, target = sample_features_and_target()

    X_train, X_valid, y_train, y_valid = split_data(features, target)

    assert len(X_train) + len(X_valid) == len(features)
    assert len(y_train) + len(y_valid) == len(target)
    assert len(X_train) == len(y_train)
    assert len(X_valid) == len(y_valid)


def test_train_model_returns_fitted_random_forest():
    """Vérifie que l'entraînement renvoie un modèle capable de prédire."""
    features, target = sample_features_and_target()

    model = train_model(features, target)
    predictions = model.predict(features)

    assert isinstance(model, RandomForestClassifier)
    assert len(predictions) == len(target)
    assert set(predictions).issubset({0, 1})


def test_save_and_load_model(tmp_path):
    """Vérifie qu'un modèle sauvegardé peut être rechargé et utilisé."""
    features, target = sample_features_and_target()
    model = train_model(features, target)
    model_path = tmp_path / "models" / "test_model.joblib"

    save_model(model, model_path)
    loaded_model = load_model(model_path)

    assert model_path.exists()
    assert (loaded_model.predict(features) == model.predict(features)).all()
