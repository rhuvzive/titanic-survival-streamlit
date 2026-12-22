# Streamlit hands-on: Penguin Explorer

Starter code for the Streamlit class (ISB, Data Science). In class we build `main.py` into a
Streamlit app that explores the Palmer Penguins data and predicts a penguin's species and body mass.

The model training is **given** (`scripts/train_model.py`), so the class can focus on Streamlit.

## Folder layout

```
handson-streamlit/
├── main.py                  ← the app we build in class (starts with the imports only)
├── scripts/train_model.py   ← trains, evaluates and saves the models (given)
├── models/                  ← created by scripts/train_model.py (the app loads these)
├── data/penguins_size.csv   ← the dataset
└── requirements.txt
```

## Setup

```bash
git clone https://github.com/LuisSsiuL/handson-streamlit.git
cd handson-streamlit

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/train_model.py      # REQUIRED once: creates models/ with your scikit-learn version
streamlit run main.py
```

Python 3.10 or newer.

## Dataset

Palmer Archipelago (Antarctica) penguin data, `penguins_size.csv` from Kaggle
(Gorman, Williams & Fraser, 2014; collected at Palmer Station, Antarctica LTER).

## Why the models are not in the repo

A model saved with one scikit-learn version may not load in another (a model saved with 1.6 crashes
in 1.10). So everyone trains once on their own laptop. When you deploy your own app later, DO commit
`models/*.joblib` and pin the exact versions in `requirements.txt` (`pip freeze`).

## Week 14 practice: Titanic Survival Explorer

The practice app and trainer are included alongside the Penguin Explorer:

1. Download `train.csv` from Kaggle's **Titanic: Machine Learning from Disaster** competition and place it at `data/train.csv`.
2. Train and save the classifier: `python scripts/train_titanic_model.py`.
3. Run the app: `streamlit run titanic_app.py`.

The app includes filtered passenger data, survival summaries, explanatory charts for survival by class and sex, age, and fare, plus a form that reports the estimated survival probability. The trainer uses a stratified train/test split, imputes missing values, one-hot encodes categorical columns, prints evaluation metrics, then retrains on all labeled rows for the app.
