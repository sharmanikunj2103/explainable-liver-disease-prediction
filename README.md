# Explainable Liver Disease Prediction

This repo trains a model that predicts liver disease from routine
blood test results, then explains each prediction in plain words.

Liver disease often shows no symptoms until it is advanced. Routine
blood tests can flag risk early, when care still changes the outcome.
Chronic liver disease is a growing cause of death in the United
States, driven by fatty liver disease and alcohol related liver
disease. A transparent model that shows its reasons is easier for a
doctor to trust and to act on.

## What it does

- Loads the Indian Liver Patient Dataset, 583 patients, public data
  from the UCI Machine Learning Repository
- Trains a random forest classifier
- Reports scores on a test set the model never saw in training
- Explains predictions with SHAP, so every prediction can be traced
  back to the inputs that drove it
- Explains one patient at a time in plain words

## Results

Measured by running `python src/train.py` on 8 December 2026.
Test set: 117 patients. Training set: 466 patients.

| Measure | Value |
|---|---|
| Accuracy | 0.73 |
| Precision | 0.79 |
| Recall | 0.83 |
| F1 | 0.81 |
| ROC AUC | 0.77 |

Confusion matrix on the test set:

|  | Predicted no disease | Predicted disease |
|---|---|---|
| Actual no disease | 16 | 18 |
| Actual disease | 14 | 69 |

The model caught 69 of 83 disease cases in the test set and missed
14. It raised 18 false alarms out of 34 patients without disease.

Inputs that mattered most, by mean absolute SHAP value:

1. alkaline_phosphotase
2. total_bilirubin
3. age
4. aspartate_aminotransferase
5. direct_bilirubin
6. alamine_aminotransferase
7. albumin
8. total_proteins

Plots are in `outputs/shap_summary.png` and
`outputs/shap_importance.png`. Full numbers are in
`outputs/metrics.json`.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/train.py
python src/explain_patient.py 0
```

`explain_patient.py` takes a row number from the test set. It prints
the model probability and the five inputs that pushed the prediction
most, in plain words.

## Method

- Split: 80 percent training, 20 percent test, stratified, random
  seed 42
- Model: random forest, 300 trees, balanced class weights
- Explanations: SHAP TreeExplainer, mean absolute SHAP value for
  global importance, per patient SHAP values for single predictions

## Data

Indian Liver Patient Dataset, UCI Machine Learning Repository,
583 rows, 11 columns. The target is binarized: 1 means liver disease,
0 means no liver disease. Missing albumin and globulin ratios are
filled with the column median. See `data/README.md` for the source
link. The data set is CC BY 4.0
(Ramana and Venkateswarlu, 2012, https://doi.org/10.24432/C5D02C).
The MIT licence in this repo covers the code, not the data.

## Paper

This code is a fresh implementation written from the methods in:

Enhanced Prediction of Liver Disease Using Machine Learning: A
Comparative Analysis, IEEE GITCON 2025.
https://doi.org/10.1109/GITCON65266.2025.11379826

No code was copied from the paper or from any other source. All code
here was written from scratch for this repo.

## Limits

- Public data set of 583 patients from one region. It is not a US
  patient sample, so results do not transfer directly to US patients.
- This is research code, not a medical device, and not for clinical
  use.
- The model can be wrong. It missed 14 of 83 disease cases in the
  test set, and 18 of its 87 disease predictions were false alarms.
  The no disease class is the weaker side of this model.
