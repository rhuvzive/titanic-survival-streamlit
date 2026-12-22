# Titanic Survival App

Week 14 practice: a Streamlit app for Titanic data exploration and survival prediction.

## Run the app

The repository includes `data/train.csv` and the trained model `models/titanic.joblib`.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Retrain the model

Training stays separate from the Streamlit app. Run this after changing the data:

```bash
python train_model.py
```

The script fills missing Age, Fare, and Embarked values, one-hot encodes the features, makes a stratified train/test split, prints accuracy and a confusion matrix, then saves a RandomForestClassifier to `models/titanic.joblib`.

## Practice requirements covered

- Cached CSV loading and a passenger dataframe.
- Metrics for passengers, survival rate, and missing values.
- Two chart tabs, each with WHY, WHAT, and SO WHAT explanations.
- A required-field prediction form with a survival probability and plain-language result.
