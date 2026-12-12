"""Train a liver disease model and explain it.

The model is a random forest. We split the data into a training part
and a test part, train on the training part, and report scores on the
test part only. We then use SHAP to show which inputs push the model
toward a disease prediction. Run from the repo root with:

    python src/train.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.data import load_liver_data

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
MODELS = ROOT / "models"


def shap_matrix(explanation_values):
    """Return SHAP values for the disease class as a plain 2D array."""
    values = np.asarray(explanation_values)
    if values.ndim == 3:
        return values[:, :, 1]
    return values


def main():
    features, label = load_liver_data()
    x_train, x_test, y_train, y_test = train_test_split(
        features, label, test_size=0.2, random_state=42, stratify=label
    )
    model = RandomForestClassifier(
        n_estimators=300, random_state=42, class_weight="balanced"
    )
    model.fit(x_train, y_train)

    predicted = model.predict(x_test)
    probability = model.predict_proba(x_test)[:, 1]
    metrics = {
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "accuracy": round(float(accuracy_score(y_test, predicted)), 4),
        "precision": round(float(precision_score(y_test, predicted)), 4),
        "recall": round(float(recall_score(y_test, predicted)), 4),
        "f1": round(float(f1_score(y_test, predicted)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probability)), 4),
        "confusion_matrix": confusion_matrix(y_test, predicted).tolist(),
    }

    explainer = shap.TreeExplainer(model)
    explanation = explainer(x_test)
    values = shap_matrix(explanation.values)
    mean_abs = np.abs(values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1]
    metrics["top_features"] = [
        {"feature": features.columns[i], "mean_abs_shap": round(float(mean_abs[i]), 4)}
        for i in order[:8]
    ]

    OUTPUTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    with open(OUTPUTS / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    joblib.dump(model, MODELS / "liver_model.joblib")

    shap.summary_plot(values, x_test, show=False)
    plt.savefig(OUTPUTS / "shap_summary.png", bbox_inches="tight")
    plt.close()

    names = [features.columns[i] for i in order][::-1]
    scores = mean_abs[order][::-1]
    plt.figure(figsize=(8, 5))
    plt.barh(names, scores)
    plt.xlabel("Mean absolute SHAP value")
    plt.title("Which inputs matter most")
    plt.tight_layout()
    plt.savefig(OUTPUTS / "shap_importance.png", bbox_inches="tight")
    plt.close()

    print("Test rows:", metrics["test_rows"])
    print("Accuracy:", metrics["accuracy"])
    print("Precision:", metrics["precision"])
    print("Recall:", metrics["recall"])
    print("F1:", metrics["f1"])
    print("ROC AUC:", metrics["roc_auc"])
    print("Confusion matrix:", metrics["confusion_matrix"])
    print("Top features:")
    for item in metrics["top_features"]:
        print(" ", item["feature"], item["mean_abs_shap"])
    print("Full report:")
    print(classification_report(y_test, predicted))


if __name__ == "__main__":
    main()
