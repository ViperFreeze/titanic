"""Point d'entrée unique : exécute la pipeline Titanic de bout en bout.

Utilisation : ``uv run python main.py``
"""

from src.config import FEATURES, MODEL_PARAMS, MODEL_PATH, REPORT_PATH, TRAIN_PATH
from src.data_preprocessing import load_data, preprocess
from src.model_evaluation import evaluate_model
from src.model_training import save_model, split_data, train_model
from src.report import build_html, save_report


def main() -> None:
    """Enchaîne prétraitement, entraînement, évaluation et génération du rapport.

    Le modèle est enregistré dans ``models/`` et le rapport dans
    ``reports/index.html``.
    """
    print("1/4 Prétraitement des données...")
    features, target, data_summary = preprocess(load_data(TRAIN_PATH))

    print("2/4 Entraînement du modèle...")
    x_train, x_val, y_train, y_val = split_data(features, target)
    model = train_model(x_train, y_train)
    save_model(model, MODEL_PATH)

    print("3/4 Évaluation du modèle...")
    metrics = evaluate_model(model, x_val, y_val)
    print(f"    Accuracy : {metrics['accuracy']:.3f}")

    print("4/4 Génération du rapport...")
    html = build_html(metrics, data_summary, MODEL_PARAMS, FEATURES)
    save_report(html, REPORT_PATH)
    print(f"Rapport généré : {REPORT_PATH}")


if __name__ == "__main__":
    main()
