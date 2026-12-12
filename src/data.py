"""Load and clean the Indian Liver Patient Dataset.

The data comes from the UCI Machine Learning Repository. The file has
no header row. The target column holds 1 for liver disease and 2 for
no liver disease. We turn it into a yes or no label: 1 means disease,
0 means no disease.
"""

from pathlib import Path

import pandas as pd

COLUMN_NAMES = [
    "age",
    "gender",
    "total_bilirubin",
    "direct_bilirubin",
    "alkaline_phosphotase",
    "alamine_aminotransferase",
    "aspartate_aminotransferase",
    "total_proteins",
    "albumin",
    "albumin_globulin_ratio",
    "target",
]


def load_liver_data(data_path=None):
    """Load the liver patient file and return features and label."""
    if data_path is None:
        root = Path(__file__).resolve().parents[1]
        data_path = root / "data" / "liver_ilpd.csv"
    frame = pd.read_csv(data_path, header=None, names=COLUMN_NAMES)
    frame["gender"] = frame["gender"].map({"Male": 1, "Female": 0})
    for column in COLUMN_NAMES:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["target"])
    frame["target"] = (frame["target"] == 1).astype(int)
    for column in COLUMN_NAMES:
        if frame[column].isna().any():
            frame[column] = frame[column].fillna(frame[column].median())
    features = frame.drop(columns=["target"])
    label = frame["target"]
    return features, label
