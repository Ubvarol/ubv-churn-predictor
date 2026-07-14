# 📉 Customer Churn Predictor

Interactive Streamlit app that predicts the probability a telecom customer
churns — built for the **Kaggle Playground Series 2026** competition
(metric: ROC-AUC).

- **Model:** LightGBM, 5-fold cross-validated
- **Data:** 594,194 customers (Telco churn dataset)
- **Live app:** deployed on Streamlit Community Cloud

## Features

- **Predict tab** — set a customer profile (contract, tenure, charges,
  services…) and get a live churn probability, plus a chart showing how the
  risk falls as tenure grows.
- **How the model was built tab** — problem framing, why gradient boosting
  over deep learning, churn-by-contract analysis and feature importance.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files

```
streamlit_app/
├── app.py                  # the Streamlit app
├── requirements.txt
└── model/
    ├── churn_lgbm.joblib   # trained LightGBM model
    └── churn_meta.joblib   # feature metadata, ranges, importances
```

The model is trained in the accompanying notebook (`churn_prediction.ipynb`),
which covers EDA, honest 5-fold cross-validation, baselines and a
LightGBM + HistGradientBoosting ensemble.
