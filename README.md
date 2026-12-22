# Titanic Survival Explorer

A Streamlit app for exploring passenger survival patterns and estimating survival probability. This project is the Week 14 Streamlit practice app.

## Features

- Filter passenger records by class and sex, and download the filtered data as CSV.
- Review survival summaries and charts for outcome, passenger class, sex, age, and fare.
- Enter passenger details to receive a survival prediction and estimated probability.
- Train a reproducible classifier with missing-value handling, one-hot encoding, a stratified holdout evaluation, and a final fit on all labeled rows.

## Setup

1. Download `train.csv` from Kaggle's **Titanic: Machine Learning from Disaster** competition and save it as `data/train.csv`.
2. Create and activate a virtual environment, then install dependencies:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Train the model:

   ```bash
   python scripts/train_titanic_model.py
   ```

4. Start the app:

   ```bash
   streamlit run titanic_app.py
   ```

The trainer saves `models/titanic.joblib`. The app can show the exploration tabs without a trained model, but prediction becomes available after training.

## Dataset

The app uses Kaggle's Titanic competition training dataset, which contains passenger features and the target column `Survived`. The dataset is not included in this repository; download it from Kaggle and place it at `data/train.csv`.
