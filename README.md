# Lassa Fever Detection

A Streamlit app for exploring machine-learning models that separate Lassa-positive from Lassa-negative suspected cases, with explanations and cross-location testing.

> **Research use only.** This is not a medical device. Diagnosis needs RT-PCR testing and a qualified clinician.

## What it does

- Uploads a CSV or Excel case file and finds the target column
- Cleans and encodes the data, scales features and balances the training set with SMOTE
- Trains Random Forest, Logistic Regression, Gradient Boosting and SVM (RBF)
- Reports sensitivity, specificity, precision, F1, AUC and confusion matrices on a held-out 25% split
- Explains predictions with SHAP
- Trains on one location and tests on another
- Exports results to Excel

## Run it

```bash
pip install -r requirements.txt
streamlit run lassa_detection_app.py
```

Upload `sample_data/synthetic_lassa.csv` to try it. Recreate that file with `python make_synthetic_data.py`.

## Data

The repository contains **no patient data**. The sample file is computer-generated, so scores on it say nothing about clinical performance. `.gitignore` blocks spreadsheets and other CSV files so real records are not committed by accident.

## Known limits

- Performance depends on the uploaded dataset and has not been clinically validated.
- Check for columns recorded after diagnosis (treatment, outcome, antibody results). They leak the answer and inflate scores.

## Stack

Python, Streamlit, scikit-learn, imbalanced-learn, SHAP, Plotly, pandas

## Author

[Oluwatobi Olatunji](https://github.com/Tobby-King)
