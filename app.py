"""Titanic survival app: data exploration and passenger prediction."""
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "train.csv"
MODEL_PATH = ROOT / "models" / "titanic.joblib"
FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
COLUMN_ALIASES = {
    "survived": "Survived", "pclass": "Pclass", "sex": "Sex",
    "age": "Age", "sibsp": "SibSp", "parch": "Parch",
    "fare": "Fare", "embarked": "Embarked",
}

st.set_page_config(page_title="Titanic Survival App", page_icon="🚢", layout="wide")
st.title("🚢 Titanic Survival App")
st.write("Explore the Titanic passenger data and estimate a passenger's survival.")


@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    return data.rename(columns={column: COLUMN_ALIASES[column.lower()]
                                for column in data.columns
                                if column.lower() in COLUMN_ALIASES})


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


if not DATA_PATH.exists():
    st.error("Dataset not found. Put train.csv in the data/ folder.")
    st.stop()

df = load_data()
required = {"Survived", *FEATURES}
missing_columns = required.difference(df.columns)
if missing_columns:
    st.error(f"train.csv is missing required columns: {', '.join(sorted(missing_columns))}")
    st.stop()

passenger_count = len(df)
survival_rate = df["Survived"].mean()
missing_count = int(df[FEATURES + ["Survived"]].isna().sum().sum())
metric1, metric2, metric3 = st.columns(3)
metric1.metric("Passengers", f"{passenger_count:,}")
metric2.metric("Survival rate", f"{survival_rate:.1%}")
metric3.metric("Missing values", f"{missing_count:,}")

st.subheader("Passenger data")
st.dataframe(df, hide_index=True, use_container_width=True)

chart_class_tab, chart_profile_tab = st.tabs(["Survival by class and sex", "Age and fare"])

with chart_class_tab:
    class_rates = (df.groupby(["Pclass", "Sex"], observed=True)["Survived"]
                     .mean().reset_index())
    class_rates["Outcome"] = class_rates["Survived"].map(
        lambda rate: f"{rate:.1%} survived")
    fig = px.bar(class_rates, x="Pclass", y="Survived", color="Sex",
                 barmode="group", range_y=[0, 1],
                 labels={"Pclass": "Passenger class", "Survived": "Survival rate"},
                 title="Survival rate by passenger class and sex")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("**WHY** compare survival across passenger groups?\n\n"
                "**WHAT** survival rate varies by class and sex.\n\n"
                "**SO WHAT** these features can help explain a model's estimate.")

with chart_profile_tab:
    age_view = df.dropna(subset=["Age"]).copy()
    fig = px.histogram(age_view, x="Age", color="Survived", nbins=25,
                       barmode="overlay", opacity=0.7,
                       labels={"Survived": "Survived (0 = no, 1 = yes)"},
                       title="Passenger age by survival outcome")
    st.plotly_chart(fig, use_container_width=True)
    fare_view = df.dropna(subset=["Fare"])
    st.plotly_chart(px.box(fare_view, x="Pclass", y="Fare", color="Survived",
                           labels={"Pclass": "Passenger class", "Fare": "Fare"},
                           title="Fare distribution by class and outcome"),
                    use_container_width=True)
    st.markdown("**WHY** inspect age and fare distributions?\n\n"
                "**WHAT** the charts show how these values differ by survival and class.\n\n"
                "**SO WHAT** age and fare provide useful context, and missing ages are filled during training.")

st.subheader("Predict survival")
if not MODEL_PATH.exists():
    st.warning("Model not found. Run `python train_model.py` first.")
else:
    model = load_model()
    with st.form("survival_form"):
        left, middle, right = st.columns(3)
        pclass = left.selectbox("Passenger class", [1, 2, 3], index=None,
                                placeholder="Choose a class")
        sex = middle.selectbox("Sex", ["female", "male"], index=None,
                               placeholder="Choose sex")
        age = right.number_input("Age (years)", min_value=0.0, max_value=100.0,
                                 value=None, step=1.0, placeholder="Enter age")
        sibsp = left.number_input("Siblings / spouses aboard", min_value=0,
                                  max_value=10, value=None, step=1,
                                  placeholder="Enter a number")
        parch = middle.number_input("Parents / children aboard", min_value=0,
                                    max_value=10, value=None, step=1,
                                    placeholder="Enter a number")
        fare = right.number_input("Fare", min_value=0.0, value=None, step=1.0,
                                  placeholder="Enter fare")
        embarked = left.selectbox("Port of embarkation", ["C", "Q", "S"],
                                  index=None, placeholder="Choose a port",
                                  format_func={"C": "Cherbourg", "Q": "Queenstown",
                                               "S": "Southampton"}.get)
        submitted = st.form_submit_button("Predict survival")

    if submitted:
        values = {"Pclass": pclass, "Sex": sex, "Age": age,
                  "SibSp": sibsp, "Parch": parch, "Fare": fare,
                  "Embarked": embarked}
        empty_fields = [name for name, value in values.items() if value is None]
        if empty_fields:
            st.error("Please fill in every field before predicting.")
        else:
            new_passenger = pd.DataFrame([values])
            encoded = pd.get_dummies(new_passenger, dtype=int)
            encoded = encoded.reindex(columns=model.feature_names_in_, fill_value=0)
            prediction = int(model.predict(encoded)[0])
            probability = float(model.predict_proba(encoded)[0, 1])
            if prediction == 1:
                st.success(f"Survived. Estimated chance of survival: {probability:.1%}.")
            else:
                st.success(f"Did not survive. Estimated chance of survival: {probability:.1%}.")
