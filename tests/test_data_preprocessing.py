"""Tests du module de prétraitement des données."""

import pandas as pd
import pytest

from src.data_preprocessing import (
    count_missing_values,
    encode_features,
    fill_missing_values,
    preprocess,
)


@pytest.fixture
def sample_data():
    """Création d'un petit jeu de données pour les tests."""
    return pd.DataFrame(
        {
            "Pclass": [1, 2, None, 3, 1, 2],
            "Sex": ["female", "male", "female", None, "male", "female"],
            "SibSp": [1, 0, 1, 0, 2, 0],
            "Parch": [0, 1, 0, 2, 0, 1],
            "Survived": [1, 0, 1, 0, 1, 0],
        }
    )


def test_count_missing_values(sample_data):
    """Vérifie le nombre de valeurs manquantes."""
    result = count_missing_values(sample_data, ["Pclass", "Sex"])

    assert result == {"Pclass": 1, "Sex": 1}


def test_fill_missing_values_removes_missing_values(sample_data):
    """Vérifie que les valeurs manquantes sont bien remplacées."""
    result = fill_missing_values(sample_data, ["Pclass", "Sex"])

    assert result[["Pclass", "Sex"]].isna().sum().sum() == 0


def test_fill_missing_values_does_not_modify_original(sample_data):
    """Vérifie que les données de départ ne sont pas modifiées."""
    original = sample_data.copy()

    fill_missing_values(sample_data, ["Pclass", "Sex"])

    pd.testing.assert_frame_equal(sample_data, original)


def test_encode_features_creates_indicator_columns(sample_data):
    """Vérifie que la colonne Sex est bien encodée."""
    cleaned = fill_missing_values(sample_data, ["Sex"])
    result = encode_features(cleaned, ["Sex"])

    assert set(result.columns) == {"Sex_female", "Sex_male"}
    assert set(result.to_numpy().ravel()).issubset({0, 1})


def test_preprocess_returns_expected_shapes_and_columns(sample_data):
    """Vérifie le résultat du prétraitement des données."""
    features, target, summary = preprocess(sample_data)

    assert len(features) == len(sample_data)
    assert len(target) == len(sample_data)
    assert "Survived" not in features.columns
    assert "Sex_female" in features.columns
    assert "Sex_male" in features.columns
    assert summary["n_rows"] == len(sample_data)


def test_preprocess_has_no_missing_values_in_features(sample_data):
    """Vérifie qu'il ne reste aucune valeur manquante."""
    features, target, _ = preprocess(sample_data)

    assert features.isna().sum().sum() == 0
    assert target.isna().sum() == 0


def test_preprocess_summary_reports_missing_values(sample_data):
    """Vérifie que le résumé indique les valeurs manquantes de départ."""
    _, _, summary = preprocess(sample_data)

    assert summary["missing_values"]["Pclass"] == 1
    assert summary["missing_values"]["Sex"] == 1
