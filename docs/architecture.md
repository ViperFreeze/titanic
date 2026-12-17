# Architecture du projet Titanic

Ce document présente l'architecture du projet sous deux angles : l'architecture fonctionnelle (ce que fait la pipeline) et l'architecture technique (comment le code et les outils sont organisés). Les schémas sont écrits en Mermaid : GitHub les affiche directement.

## 1. Architecture fonctionnelle

La pipeline data part des données brutes de Kaggle et aboutit au rapport publié sur GitHub Pages.

```mermaid
flowchart LR
    A["Données brutes<br/>data/train.csv"] --> B["Prétraitement<br/>valeurs manquantes<br/>encodage de Sex"]
    B --> C["Découpage<br/>80 % entraînement<br/>20 % validation"]
    C --> D["Entraînement<br/>Random Forest"]
    D --> E["Évaluation<br/>accuracy<br/>matrice de confusion"]
    E --> F["Rapport HTML<br/>reports/index.html"]
    F --> G["Publication<br/>GitHub Pages"]
```

| Étape | Ce qui se passe |
|---|---|
| Prétraitement | Les 4 variables retenues (`Pclass`, `Sex`, `SibSp`, `Parch`) sont extraites. Les valeurs manquantes sont remplacées par la médiane ou la valeur la plus fréquente. `Sex` est transformée en deux colonnes 0/1. |
| Découpage | `test.csv` ne contient pas la colonne `Survived` : le modèle est donc évalué sur 20 % de `train.csv`. |
| Entraînement | Forêt aléatoire de 100 arbres de profondeur 5, comme dans le notebook Titanic Tutorial. |
| Évaluation | Accuracy et matrice de confusion sur le jeu de validation. |
| Rapport | Page HTML avec la version déployée (date et commit), les métriques, le modèle et un résumé des données. |

## 2. Architecture technique

### 2.1 Modules Python

`main.py` est le point d'entrée unique. Il appelle les quatre modules de `src/` dans l'ordre. Tous les paramètres et les chemins sont centralisés dans `config.py` : pour changer une variable ou un hyperparamètre, on ne modifie que ce fichier.

```mermaid
flowchart TD
    M["main.py<br/>point d'entrée"]
    P["data_preprocessing.py<br/>load_data · preprocess"]
    T["model_training.py<br/>split_data · train_model · save_model"]
    V["model_evaluation.py<br/>evaluate_model"]
    R["report.py<br/>build_html · save_report"]
    C["config.py<br/>chemins · variables · hyperparamètres"]

    M --> P --> T --> V --> R
    C -.-> P
    C -.-> T
    C -.-> M

    P -->|lit| D[("data/train.csv")]
    T -->|enregistre| MO[("models/random_forest.joblib")]
    R -->|écrit| RE[("reports/index.html")]
```

### 2.2 Structure du dépôt

```
titanic/
├── .github/workflows/   pipeline CI/CD GitHub Actions
├── data/                données Kaggle (train.csv, test.csv)
├── docs/                documentation (ce fichier)
├── models/              modèle entraîné (généré, non versionné)
├── notebooks/           notebook de départ Titanic Tutorial
├── reports/             rapport HTML (généré, non versionné)
├── src/                 code source de la pipeline
├── tests/               tests pytest
├── main.py              point d'entrée
├── pyproject.toml       dépendances et configuration de Ruff et pytest
└── uv.lock              versions exactes des dépendances
```

### 2.3 Outils

| Outil | Rôle dans le projet |
|---|---|
| uv | Crée l'environnement et installe les versions exactes de `uv.lock` (`uv sync`) |
| Ruff | Vérifie le respect de la PEP 8 (`ruff check`) et le formatage (`ruff format`) |
| pytest | Lance les tests du prétraitement, de l'entraînement et de l'évaluation |
| Git et GitHub | Versionnement, branches `feature/...`, pull requests relues |
| GitHub Projects | Tableau Kanban de suivi des tâches et des issues |
| GitHub Actions | Pipeline CI/CD |
| GitHub Pages | Hébergement du rapport du modèle |

### 2.4 Pipeline CI/CD

La CI s'exécute à chaque pull request et à chaque push. Le déploiement n'a lieu que sur `main`, si la CI est verte, et après l'approbation d'un membre de l'équipe.

```mermaid
flowchart LR
    E["Pull request<br/>ou push sur main"] --> I["Installation<br/>uv sync"]
    I --> L["Lint<br/>ruff check<br/>ruff format --check"]
    L --> T["Tests<br/>pytest"]
    T --> Q{"Branche main ?"}
    Q -- non --> F["Fin : CI uniquement"]
    Q -- oui --> B["Génération du rapport<br/>uv run python main.py"]
    B --> A["Approbation<br/>environnement production"]
    A --> G["Publication<br/>GitHub Pages"]
```
