"""Explain one patient prediction in plain words.

Loads the trained model, takes one row from the test split, and lists
the inputs that pushed the prediction toward or away from disease.
Run from the repo root with:

    python src/explain_patient.py
    python src/explain_patient.py 5

The number picks a row from the test split. Train the model first with
python src/train.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import shap
from sklearn.model_selection import train_test_split

from src.data import load_liver_data
from src.train import shap_matrix

ROOT = Path(__file__).resolve().parents[1]


def main():
    row_number = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    features, label = load_liver_data()
    _, x_test, _, y_test = train_test_split(
        features, label, test_size=0.2, random_state=42, stratify=label
    )
    model = joblib.load(ROOT / "models" / "liver_model.joblib")
    row = x_test.iloc[[row_number]]
    explainer = shap.TreeExplainer(model)
    explanation = explainer(row)
    values = shap_matrix(explanation.values)[0]
    probability = float(model.predict_proba(row)[0, 1])
    actual = int(y_test.iloc[row_number])
    order = sorted(range(len(values)), key=lambda i: abs(values[i]), reverse=True)
    print("Patient row:", row_number)
    print("Model probability of liver disease:", round(probability, 3))
    print("Actual label (1 means disease):", actual)
    print("Top factors:")
    for i in order[:5]:
        name = features.columns[i]
        value = row.iloc[0, i]
        push = "toward disease" if values[i] > 0 else "away from disease"
        print(f"  {name} = {value}: SHAP {values[i]:.3f}, pushes {push}")


if __name__ == "__main__":
    main()
