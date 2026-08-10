# Customer Churn Prediction

An end-to-end Python data science project for predicting customer churn and turning model output into actionable retention insights.

## What this project covers

- Data validation and exploratory analysis
- Missing-value handling and feature engineering
- Categorical encoding and numerical scaling
- Logistic regression and random forest baselines
- Stratified cross-validation
- Precision, recall, F1, ROC-AUC and confusion matrix evaluation
- Feature importance analysis
- Reproducible training and prediction scripts
- Unit tests for core preprocessing logic

## Project structure

```text
customer-churn-prediction/
├── data/
│   └── README.md
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── features.py
│   ├── model.py
│   ├── evaluate.py
│   └── train.py
├── tests/
│   └── test_features.py
├── requirements.txt
└── README.md
```

## Dataset

The code is designed around a tabular customer dataset containing demographic, subscription, usage and billing attributes with a binary `churn` target. The repository keeps data-generation/loading separate from the modeling code so a real business dataset can be plugged in without changing the pipeline.

## Running the project

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.train
pytest
```

The training script creates a reproducible demonstration dataset when no CSV is supplied, trains two classifiers, evaluates them, and prints the selected model metrics.
