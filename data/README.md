# Data

The file `liver_ilpd.csv` is the Indian Liver Patient Dataset from the
UCI Machine Learning Repository, a public data set for research use.

Source: https://archive.ics.uci.edu/ml/machine-learning-databases/00225/Indian%20Liver%20Patient%20Dataset%20(ILPD).csv

It has 583 rows and 11 columns. The last column is the target. A value
of 1 means the patient has liver disease. A value of 2 means the
patient does not have liver disease. This repo turns the target into a
yes or no label, 1 for disease and 0 for no disease.

A few rows have a missing albumin and globulin ratio. The loader in
`src/data.py` fills them with the median of the column.

## Licence and citation

The code in this repo is MIT licensed (see `../LICENSE`). The data set
is not covered by that licence. The ILPD data set is licensed under
Creative Commons Attribution 4.0 International (CC BY 4.0):
https://creativecommons.org/licenses/by/4.0/

Cite it as: Ramana, B. V., and Venkateswarlu, N. B. (2012). ILPD
(Indian Liver Patient Dataset) [Data set]. UCI Machine Learning
Repository. https://doi.org/10.24432/C5D02C

Changes made here: the target was recoded to a yes or no label, as
described above. Missing values are filled at load time, not in the
file.
