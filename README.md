# Titanic Survival Explorer

A Streamlit app for exploring passenger survival patterns and estimating survival probability. This is the Week 14 Streamlit practice app.

## Features

- Filter passenger records by class and sex, and download the filtered data as CSV.
- Review survival summaries and charts for outcome, passenger class, sex, age, and fare.
- Enter passenger details to receive a survival prediction and estimated probability.
- Train a reproducible classifier with missing-value handling, one-hot encoding, a stratified holdout evaluation, and a final fit on all labeled rows.

## Run locally

The repository includes the Titanic data in `data/train.csv` and a trained model in `models/titanic.joblib`.

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run titanic_app.py
```

To retrain the model after changing the data, run:

```bash
python scripts/train_titanic_model.py
```

The app accepts the standard Kaggle Titanic column names and lowercase equivalents. The trainer prints holdout metrics, then fits the final model on all labeled rows.

## Project files

- `titanic_app.py` — Streamlit dashboard and survival prediction form.
- `data/train.csv` — passenger records used by the app and trainer.
- `models/titanic.joblib` — trained scikit-learn pipeline used for predictions.
- `scripts/train_titanic_model.py` — model training and evaluation script.
- `requirements.txt` — Python dependencies.
