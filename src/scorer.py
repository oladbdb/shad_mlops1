import json
import logging
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier

# Настройка логгера
logger = logging.getLogger(__name__)

logger.info('Importing pretrained model...')

# Import model
model = CatBoostClassifier()
model.load_model('./models/my_catboost.cbm')

# Define optimal threshold
model_th = 0.98
logger.info('Pretrained model imported successfully...')

# Make prediction
def make_pred(dt, path_to_file):

    scores = model.predict_proba(dt)[:, 1]

    # Make submission dataframe
    submission = pd.DataFrame({
        'index':  pd.read_csv(path_to_file).index,
        'prediction': (scores > model_th) * 1
    })
    logger.info('Prediction complete for file: %s', path_to_file)

    # Return proba for positive class
    return submission, scores

def save_top_feature_importances(output_dir):
    """
    Сохраняет top-5 feature importances модели в json.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    importances = model.get_feature_importance()

    if model.feature_names_:
        feature_names = model.feature_names_
    else:
        feature_names = [f"feature_{i}" for i in range(len(importances))]

    top_features = sorted(
        zip(feature_names, importances),
        key=lambda x: x[1],
        reverse=True
    )[:5]

    result = {
        feature_name: float(feature_importance)
        for feature_name, feature_importance in top_features
    }

    output_path = output_dir / "feature_importances_top5.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=4)

    logger.info("Top-5 feature importances saved to %s", output_path)


def save_scores_density(scores, output_dir):
    """
    Сохраняет график распределения предсказанных скоров модели.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "prediction_scores_density.png"

    plt.figure(figsize=(8, 5))
    plt.hist(scores, bins=30, density=True)
    plt.title("Density of predicted model scores")
    plt.xlabel("Predicted score")
    plt.ylabel("Density")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

    logger.info("Prediction scores density plot saved to %s", output_path)