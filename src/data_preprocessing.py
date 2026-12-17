"""Chargement, nettoyage et préparation des données Titanic.

Ce module lit les fichiers CSV, remplace les valeurs manquantes, encode les
variables catégorielles et sépare les variables explicatives de la cible.
Il produit aussi un résumé des données repris dans le rapport HTML.
"""

from pathlib import Path

import pandas as pd

from src.config import FEATURES, TARGET


def load_data(path: Path) -> pd.DataFrame:
    """Charge un fichier CSV dans un DataFrame.

    Args:
        path: Chemin du fichier CSV à lire.

    Returns:
        Les données du fichier sous forme de DataFrame.
    """
    return pd.read_csv(path)


def count_missing_values(df: pd.DataFrame, columns: list[str]) -> dict[str, int]:
    """Compte les valeurs manquantes de chaque colonne demandée.

    Args:
        df: Données à analyser.
        columns: Noms des colonnes à contrôler.

    Returns:
        Un dictionnaire qui associe à chaque colonne son nombre de valeurs
        manquantes.
    """
    return {column: int(df[column].isna().sum()) for column in columns}


def fill_missing_values(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Remplace les valeurs manquantes : médiane si numérique, mode sinon.

    Les données d'origine ne sont pas modifiées : la fonction travaille sur
    une copie.

    Args:
        df: Données contenant des valeurs manquantes.
        columns: Noms des colonnes à compléter.

    Returns:
        Une copie des données sans valeur manquante dans les colonnes
        demandées.
    """
    df = df.copy()
    for column in columns:
        if pd.api.types.is_numeric_dtype(df[column]):
            df[column] = df[column].fillna(df[column].median())
        else:
            df[column] = df[column].fillna(df[column].mode()[0])
    return df


def encode_features(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Transforme les variables catégorielles en colonnes indicatrices 0/1.

    Par exemple, la colonne ``Sex`` devient ``Sex_female`` et ``Sex_male``.
    Les colonnes numériques sont conservées telles quelles.

    Args:
        df: Données déjà nettoyées.
        columns: Noms des colonnes à garder et à encoder.

    Returns:
        Les variables explicatives prêtes pour le modèle.
    """
    return pd.get_dummies(df[columns], dtype=int)


def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Prépare les données pour le modèle.

    Enchaîne le comptage des valeurs manquantes, leur remplacement et
    l'encodage des variables définies dans ``config.FEATURES``.

    Args:
        df: Données brutes contenant les variables et la cible.

    Returns:
        Un tuple ``(features, target, summary)`` : les variables explicatives
        X, la cible y et un résumé des données (nombre de lignes et valeurs
        manquantes traitées) affiché dans le rapport.
    """
    summary = {
        "n_rows": len(df),
        "missing_values": count_missing_values(df, FEATURES),
    }
    cleaned_df = fill_missing_values(df, FEATURES)
    features = encode_features(cleaned_df, FEATURES)
    target = cleaned_df[TARGET]
    return features, target, summary
