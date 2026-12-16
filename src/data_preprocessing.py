"""Chargement, nettoyage et préparation des données Titanic."""

from pathlib import Path

import pandas as pd

from src.config import FEATURES, TARGET


def load_data(path: Path) -> pd.DataFrame:
    """Charge un fichier CSV dans un DataFrame."""
    return pd.read_csv(path)


def count_missing_values(df: pd.DataFrame, columns: list[str]) -> dict[str, int]:
    """Compte les valeurs manquantes de chaque colonne demandée."""
    return {column: int(df[column].isna().sum()) for column in columns}


def fill_missing_values(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Remplace les valeurs manquantes : médiane si numérique, mode sinon."""
    df = df.copy()
    for column in columns:
        if pd.api.types.is_numeric_dtype(df[column]):
            df[column] = df[column].fillna(df[column].median())
        else:
            df[column] = df[column].fillna(df[column].mode()[0])
    return df


def encode_features(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Transforme les variables catégorielles en colonnes indicatrices 0/1."""
    return pd.get_dummies(df[columns], dtype=int)


def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Prépare les données pour le modèle.

    Retourne les variables explicatives X, la cible y et un résumé
    des données (nombre de lignes, valeurs manquantes traitées) pour le rapport.
    """
    summary = {
        "n_rows": len(df),
        "missing_values": count_missing_values(df, FEATURES),
    }
    cleaned_df = fill_missing_values(df, FEATURES)
    features = encode_features(cleaned_df, FEATURES)
    target = cleaned_df[TARGET]
    return features, target, summary
