"""Génération de la page HTML qui présente les résultats du modèle.

La page ``reports/index.html`` réunit la version déployée (date et commit),
les métriques, la description du modèle et un résumé des données. C'est elle
qui est publiée sur GitHub Pages par la pipeline CI/CD.
"""

import os
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def get_commit_hash() -> str:
    """Retourne le hash court du commit déployé (GitHub Actions ou Git local).

    Sur GitHub Actions, le hash est lu dans la variable d'environnement
    ``GITHUB_SHA``. En local, il est obtenu avec ``git rev-parse``.

    Returns:
        Les 7 premiers caractères du hash, ou ``"inconnu"`` si Git n'est pas
        disponible.
    """
    github_sha = os.environ.get("GITHUB_SHA")
    if github_sha:
        return github_sha[:7]
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except subprocess.CalledProcessError, FileNotFoundError:
        return "inconnu"


def build_table(rows: dict) -> str:
    """Construit un tableau HTML à deux colonnes à partir d'un dictionnaire.

    Args:
        rows: Libellés (clés) et valeurs à afficher, une ligne par entrée.

    Returns:
        Le code HTML du tableau.
    """
    lines = "".join(
        f"<tr><th>{key}</th><td>{value}</td></tr>" for key, value in rows.items()
    )
    return f"<table>{lines}</table>"


def build_confusion_matrix_table(matrix: list[list[int]]) -> str:
    """Construit le tableau HTML de la matrice de confusion.

    Args:
        matrix: Matrice 2 x 2 renvoyée par ``compute_confusion_matrix``.

    Returns:
        Le code HTML du tableau, avec les classes réelles en lignes et les
        classes prédites en colonnes.
    """
    (true_neg, false_pos), (false_neg, true_pos) = matrix
    return (
        "<table>"
        "<tr><th></th><th>Prédit : décédé</th><th>Prédit : survivant</th></tr>"
        f"<tr><th>Réel : décédé</th><td>{true_neg}</td><td>{false_pos}</td></tr>"
        f"<tr><th>Réel : survivant</th><td>{false_neg}</td><td>{true_pos}</td></tr>"
        "</table>"
    )


def build_html(
    metrics: dict, data_summary: dict, model_params: dict, features: list[str]
) -> str:
    """Assemble la page HTML complète du rapport.

    Args:
        metrics: Métriques renvoyées par ``evaluate_model``.
        data_summary: Résumé des données renvoyé par ``preprocess``.
        model_params: Hyperparamètres du modèle.
        features: Variables retenues pour l'entraînement.

    Returns:
        Le document HTML complet.
    """
    deployment = {
        "Date": datetime.now(ZoneInfo("Europe/Paris")).strftime("%d/%m/%Y %H:%M"),
        "Commit": get_commit_hash(),
    }
    data = {
        "Nombre de lignes": data_summary["n_rows"],
        "Valeurs manquantes traitées": data_summary["missing_values"],
    }
    model = {
        "Modèle": "RandomForestClassifier",
        "Paramètres": model_params,
        "Variables retenues": ", ".join(features),
    }
    return f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<title>Rapport du modèle Titanic</title>
<style>
  body {{ font-family: sans-serif; max-width: 800px; margin: 2rem auto; }}
  table {{ border-collapse: collapse; margin-bottom: 1.5rem; }}
  th, td {{ border: 1px solid #ccc; padding: 0.4rem 0.8rem; text-align: left; }}
  th {{ background: #f2f2f2; }}
</style>
</head>
<body>
<h1>Rapport du modèle de survie du Titanic</h1>
<h2>Version déployée</h2>
{build_table(deployment)}
<h2>Métriques d'évaluation</h2>
{build_table({"Accuracy": f"{metrics['accuracy']:.3f}"})}
{build_confusion_matrix_table(metrics["confusion_matrix"])}
<h2>Modèle</h2>
{build_table(model)}
<h2>Données</h2>
{build_table(data)}
</body>
</html>
"""


def save_report(html: str, path: Path) -> None:
    """Enregistre la page HTML sur le disque.

    Le dossier de destination est créé s'il n'existe pas.

    Args:
        html: Contenu de la page.
        path: Chemin du fichier à écrire.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
