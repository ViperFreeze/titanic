# Titanic : de notebook à projet Python

Projet d'Ingénierie logicielle appliquée à un projet Data (BUT VCOD, 2026-2027).

On part du notebook Kaggle **« Titanic Tutorial »** (un Random Forest sur 4 variables) pour en faire un vrai projet Python : un code découpé en modules, des paramètres regroupés dans un seul fichier, un environnement reproductible, des tests, une CI/CD et un rapport publié sur GitHub Pages.

Soutenance : **12 janvier 2027**.

## Objectifs du projet

- **Refactoriser** le notebook en modules Python réutilisables, lancés depuis un point d'entrée unique (`main.py`).
- **Appliquer les bonnes pratiques de code** : PEP 8 vérifiée avec Ruff, annotations de type, docstrings, tests pytest et environnement reproductible avec uv.
- **Travailler en équipe avec Git et GitHub** : branches `feature/...`, pull requests relues et tableau Kanban GitHub Projects.
- **Automatiser** avec une pipeline CI/CD GitHub Actions qui vérifie le code puis publie un rapport du modèle sur GitHub Pages après approbation.

## Rapport du modèle

Le rapport est publié sur GitHub Pages à chaque mise à jour validée de `main` :

👉 **https://viperfreeze.github.io/titanic/**

Il présente l'accuracy et la matrice de confusion, le modèle avec ses paramètres et ses variables, un résumé des données ainsi que la date et le commit de la version déployée.

---

## Démarrage rapide

### Avec un Codespace (recommandé)

1. Sur la page du dépôt : **Code → Codespaces → +** (sur la branche `main`).
2. Dans le terminal du Codespace :

```bash
uv sync                    # installe exactement les versions de uv.lock
uv run python main.py      # lance toute la pipeline
```

Chacun utilise **son propre** Codespace : ce qui n'a pas été poussé sur GitHub n'est visible que par son auteur.

### En local

Il faut avoir [uv](https://docs.astral.sh/uv/) installé.

```bash
git clone https://github.com/ViperFreeze/titanic.git
cd titanic
uv sync
uv run python main.py
```

### Résultat attendu

```
1/4 Prétraitement des données...
2/4 Entraînement du modèle...
3/4 Évaluation du modèle...
    Accuracy : 0.760
4/4 Génération du rapport...
Rapport généré : .../reports/index.html
```

Le modèle (`models/random_forest.joblib`) et le rapport (`reports/index.html`) **ne sont pas sur GitHub** : ils sont exclus par le `.gitignore`, parce qu'ils sont regénérés à chaque exécution de `main.py`.

---

## Arborescence

```
titanic/
├── .github/workflows/      # CI/CD GitHub Actions (étape 5)
├── data/
│   ├── train.csv           # données d'entraînement (avec Survived)
│   └── test.csv            # données Kaggle (sans Survived)
├── docs/                   # documentation, schéma d'architecture
├── models/                 # modèle entraîné (généré, non versionné)
├── notebooks/
│   └── titanic-tutorial.ipynb   # notebook de référence, à ne pas modifier
├── reports/                # rapport HTML (généré, non versionné)
├── src/
│   ├── config.py               # tous les paramètres
│   ├── data_preprocessing.py   # chargement et préparation des données
│   ├── model_training.py       # découpage, entraînement, sauvegarde
│   ├── model_evaluation.py     # accuracy et matrice de confusion
│   └── report.py               # génération de reports/index.html
├── tests/                  # tests pytest (étape 2)
├── main.py                 # point d'entrée unique
├── pyproject.toml          # dépendances, configuration de Ruff et pytest
└── uv.lock                 # versions exactes des dépendances (versionné)
```

---

## Fonctionnement de la pipeline

```
train.csv → prétraitement → entraînement → évaluation → rapport → reports/index.html
```

| Module | Rôle |
|---|---|
| `config.py` | Chemins relatifs à la racine du projet, cible (`Survived`), variables (`Pclass`, `Sex`, `SibSp`, `Parch`), `RANDOM_STATE = 1`, `TEST_SIZE = 0.2`, hyperparamètres du modèle (`n_estimators=100`, `max_depth=5`). |
| `data_preprocessing.py` | `load_data`, `count_missing_values`, `fill_missing_values` (médiane ou valeur la plus fréquente), `encode_features` (`get_dummies` sur `Sex`), `preprocess` qui renvoie X, y et un résumé des données. |
| `model_training.py` | `split_data` (80 % entraînement / 20 % validation, soit 712 / 179 lignes), `train_model` (`RandomForestClassifier`), `save_model` / `load_model` avec joblib. |
| `model_evaluation.py` | `evaluate_model` : renvoie l'accuracy et la matrice de confusion. |
| `report.py` | Génère la page HTML : date et hash du commit (`GITHUB_SHA` en CI, sinon `git rev-parse`), métriques, description du modèle et des données. |
| `main.py` | Enchaîne les 4 étapes dans l'ordre. |

Le schéma complet de l'architecture fonctionnelle et technique, avec la pipeline CI/CD, se trouve dans [`docs/architecture.md`](docs/architecture.md).

**Pour modifier le modèle** (ajouter une variable, changer un hyperparamètre), on ne touche **qu'à `src/config.py`**.

On évalue sur 20 % de `train.csv` parce que `test.csv` ne contient pas la colonne `Survived`.

---

## Qualité du code

```bash
uv run ruff check .            # linter
uv run ruff format .           # formate le code
uv run ruff format --check .   # vérifie le format sans modifier (comme la CI)
uv run pytest                  # lance les tests
```

Ruff ignore le dossier `notebooks/` (voir `pyproject.toml`) pour que le notebook de référence reste intact.

Chaque module et chaque fonction doit avoir une **docstring** et des **annotations de type**.

## Documentation

- **Docstrings** : chaque module et chaque fonction est documenté selon la PEP 257. Une ligne de résumé, puis le rôle des paramètres (`Args`) et ce qui est renvoyé (`Returns`). On peut les lire depuis Python, par exemple :

```bash
uv run python -c "import src.data_preprocessing as m; help(m.preprocess)"
```

- **Architecture** : [`docs/architecture.md`](docs/architecture.md) contient les schémas de la pipeline data, des modules Python et de la CI/CD. Ils sont repris dans les slides de soutenance.
- **README** : ce fichier, qui explique l'installation, l'utilisation et l'organisation de l'équipe.

**Avant chaque commit** : `ruff check` et `ruff format --check` doivent passer, sinon la CI échouera.

---

## Règles de travail en groupe

1. **On ne pousse jamais directement sur `main`.** `main` doit toujours contenir du code qui marche.
2. On part d'un `main` à jour et on crée une branche par tâche :

```bash
git checkout main
git pull
git checkout -b feature/<nom-de-la-tache>
```

3. On commite régulièrement avec des messages clairs, puis on pousse la branche :

```bash
git add .
git commit -m "Ajout des tests du prétraitement"
git push -u origin feature/<nom-de-la-tache>
```

4. On ouvre une **Pull Request** vers `main` et on la lie à son issue (`Closes #<numéro>` dans la description).
5. La PR est **relue et approuvée par un autre membre** avant la fusion. L'auteur ne fusionne pas sa propre PR sans relecture.
6. Après la fusion, chacun repasse sur `main` et fait `git pull`.

Le sujet exige que **chaque membre apparaisse dans l'historique Git** : chacun doit commiter son travail lui-même, depuis son compte.

Les tâches sont suivies dans le **[Kanban](https://github.com/users/ViperFreeze/projects/3)** et les **issues** du dépôt : une issue par tâche, assignée à son responsable et fermée par sa PR (`Closes #<numéro>`).

Nommage des branches : `feature/...` pour une fonctionnalité, `fix/...` pour une correction.

---

## Avancement

| Étape | Contenu | Statut |
|---|---|---|
| 1 | Structure du projet, modules, `main.py`, rapport HTML | ✅ Terminée (PR #1) |
| 2 | Tests pytest | ✅ Terminée (13 tests réussis) |
| 3 | Docstrings PEP 257, README, schéma d'architecture (`docs/`) | ✅ Terminée |
| 4 | Branches, protection de `main`, Kanban | 🔄 En cours (Kanban et issues en place) |
| 5 | CI/CD GitHub Actions, déploiement sur GitHub Pages avec approbation | ⬜ À faire |

### Tests

Les tests unitaires sont organisés dans trois fichiers

- `tests/test_data_preprocessing.py` — 7 tests
- `tests/test_model_evaluation.py` — 3 tests
- `tests/test_model_training.py` — 3 tests

Pour exécuter les tests

```bash
uv run pytest -v
```

La configuration de pytest dans `pyproject.toml` permet de détecter correctement le dossier `src`.

Dernière vérification sur `main` — 13 tests réussis avec `uv run pytest -v`.

### Membres

| Membre | Partie | Contribution |
|---|---|---|
| Axel | Étape 1 | Refactorisation du notebook en modules (`src/`), configuration, `main.py` et rapport HTML |
| Cham | Étape 2 | Tests pytest du prétraitement, de l'entraînement et de l'évaluation |
| Lydia | Étape 3 | Documentation : docstrings, README et schéma d'architecture |
| Enzo | Étape 4 | Organisation Git et GitHub : branches, protection de `main`, Kanban |
| Sony | Étape 5 | Pipeline CI/CD GitHub Actions et publication sur GitHub Pages |
| Commun | Étapes 6 et 7 | Slides et démo de la soutenance |

**Rôles** : Code Master : Enzo · Data Master : Axel
