"""Train a reproducible Titanic survival classifier from Kaggle train.csv."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
data_path = ROOT / "data" / "train.csv"
if not data_path.exists():
    raise SystemExit("Download Kaggle Titanic train.csv and save it to data/train.csv")

df = pd.read_csv(data_path)
aliases = {
    "survived": "Survived", "pclass": "Pclass", "sex": "Sex",
    "age": "Age", "sibsp": "SibSp", "parch": "Parch",
    "fare": "Fare", "embarked": "Embarked",
}
df = df.rename(columns={column: aliases[column.lower()] for column in df.columns
                        if column.lower() in aliases})
features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
X, y = df[features], df["Survived"]
numeric = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
categorical = ["Sex", "Embarked"]
preprocess = ColumnTransformer([
    ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
    ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
])
model = Pipeline([("preprocess", preprocess), ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, predictions):.3f}")
print("Confusion matrix:\n", confusion_matrix(y_test, predictions))
print(classification_report(y_test, predictions, target_names=["Did not survive", "Survived"]))
model.fit(X, y)
output = ROOT / "models" / "titanic.joblib"
output.parent.mkdir(exist_ok=True)
joblib.dump(model, output)
print(f"Saved model to {output}")
