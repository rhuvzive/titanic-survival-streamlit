"""Train and evaluate the Titanic RandomForest model; never run inside the app."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "train.csv"
MODEL_PATH = ROOT / "models" / "titanic.joblib"
FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
ALIASES = {
    "survived": "Survived", "pclass": "Pclass", "sex": "Sex",
    "age": "Age", "sibsp": "SibSp", "parch": "Parch",
    "fare": "Fare", "embarked": "Embarked",
}

if not DATA_PATH.exists():
    raise SystemExit("Dataset not found. Put train.csv in the data/ folder.")

df = pd.read_csv(DATA_PATH)
df = df.rename(columns={column: ALIASES[column.lower()]
                        for column in df.columns if column.lower() in ALIASES})
required = {"Survived", *FEATURES}
missing_columns = required.difference(df.columns)
if missing_columns:
    raise SystemExit(f"train.csv is missing required columns: {', '.join(sorted(missing_columns))}")

def prepare_features(frame):
    X = frame[FEATURES].copy()
    # Fill missing values before one-hot encoding so training and prediction use the same columns.
    X["Age"] = X["Age"].fillna(X["Age"].median())
    X["Fare"] = X["Fare"].fillna(X["Fare"].median())
    X["Embarked"] = X["Embarked"].fillna(X["Embarked"].mode().iloc[0])
    return pd.get_dummies(X, dtype=int)

X = prepare_features(df)
y = df["Survived"].astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, predictions):.3f}")
print("Confusion matrix:")
print(confusion_matrix(y_test, predictions))

# Save a model trained on all labeled passenger rows for the app.
model.fit(X, y)
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_PATH)
print(f"Saved model to {MODEL_PATH}")
