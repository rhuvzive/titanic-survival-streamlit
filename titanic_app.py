"""Titanic Survival Explorer — Week 14 Streamlit practice."""
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

HERE = Path(__file__).parent
DATA_PATH = HERE / "data" / "train.csv"
MODEL_PATH = HERE / "models" / "titanic.joblib"

st.set_page_config(page_title="Titanic Survival Explorer", page_icon="🚢", layout="wide")
st.title("🚢 Titanic Survival Explorer")
st.write("Explore passenger survival patterns and estimate survival for a passenger.")
st.caption("Dataset: Kaggle Titanic — Machine Learning from Disaster")


@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    aliases = {
        "survived": "Survived", "pclass": "Pclass", "sex": "Sex",
        "age": "Age", "sibsp": "SibSp", "parch": "Parch",
        "fare": "Fare", "embarked": "Embarked",
    }
    return data.rename(columns={column: aliases[column.lower()] for column in data.columns
                                if column.lower() in aliases})


if not DATA_PATH.exists():
    st.error("Dataset not found. Download Kaggle's train.csv and save it to data/train.csv.")
    st.stop()

df = load_data()

with st.sidebar:
    st.header("Filters")
    selected_class = st.multiselect("Passenger class", [1, 2, 3], default=[1, 2, 3])
    selected_sex = st.multiselect("Sex", sorted(df["Sex"].dropna().unique()), default=sorted(df["Sex"].dropna().unique()))
    view = df[df["Pclass"].isin(selected_class) & df["Sex"].isin(selected_sex)]
    st.download_button("Download filtered CSV", view.to_csv(index=False), "titanic_filtered.csv", "text/csv")

if view.empty:
    st.warning("Choose at least one class and sex.")
    st.stop()

survival = view["Survived"].mean()
a, b, c, d = st.columns(4)
a.metric("Passengers", f"{len(view):,}")
b.metric("Survival rate", f"{survival:.1%}")
c.metric("Average age", f"{view['Age'].mean():.1f} years")
d.metric("Missing values", int(view.isna().sum().sum()))

tab_overview, tab_class, tab_age, tab_fare, tab_predict = st.tabs(
    ["Overview", "By class and sex", "Age", "Fare", "Predict"]
)

with tab_overview:
    counts = view["Survived"].map({0: "Did not survive", 1: "Survived"}).value_counts().rename_axis("Outcome").reset_index(name="Passengers")
    st.plotly_chart(px.bar(counts, x="Outcome", y="Passengers", color="Outcome", text_auto=True), use_container_width=True)
    st.info(f"**Why:** Compare outcomes across all selected passengers. **What:** {survival:.1%} survived. **So what:** Overall survival is a useful baseline for evaluating predictions.")

with tab_class:
    group = view.assign(Outcome=view["Survived"].map({0: "Did not survive", 1: "Survived"}))
    st.plotly_chart(px.histogram(group, x="Pclass", color="Outcome", barmode="group", category_orders={"Pclass": [1, 2, 3]}), use_container_width=True)
    rate = view.groupby(["Pclass", "Sex"], observed=True)["Survived"].mean().reset_index()
    st.plotly_chart(px.bar(rate, x="Pclass", y="Survived", color="Sex", barmode="group", range_y=[0, 1], labels={"Survived": "Survival rate"}), use_container_width=True)
    st.info("**Why:** Class and sex may relate to survival. **What:** The chart compares survival rates for each group. **So what:** Group differences help explain the model, but do not determine an individual outcome.")

with tab_age:
    st.plotly_chart(px.histogram(view, x="Age", color="Survived", nbins=30, barmode="overlay", opacity=.7), use_container_width=True)
    st.info("**Why:** Age distributions can reveal patterns among survivors. **What:** Each bar counts passengers by age range and outcome. **So what:** Age may help the model, while missing ages need handling during training.")

with tab_fare:
    st.plotly_chart(px.box(view, x="Pclass", y="Fare", color="Survived", points="outliers"), use_container_width=True)
    st.info("**Why:** Fare provides another view of passenger class and travel conditions. **What:** Boxes show fare distributions by class and outcome. **So what:** Fare can carry useful signal, though extreme values can affect a model.")

with tab_predict:
    if not MODEL_PATH.exists():
        st.warning("Train the model first with `python scripts/train_titanic_model.py`.")
    else:
        @st.cache_resource
        def load_model():
            return joblib.load(MODEL_PATH)

        model = load_model()
        st.subheader("Passenger details")
        with st.form("passenger_form"):
            c1, c2, c3 = st.columns(3)
            pclass = c1.selectbox("Passenger class", [1, 2, 3])
            sex = c2.selectbox("Sex", ["female", "male"])
            age = c3.number_input("Age (years)", min_value=0.0, max_value=100.0, value=30.0)
            sibsp = c1.number_input("Siblings / spouses aboard", min_value=0, max_value=10, value=0)
            parch = c2.number_input("Parents / children aboard", min_value=0, max_value=10, value=0)
            fare = c3.number_input("Fare (£)", min_value=0.0, value=32.0)
            embarked = c1.selectbox("Port of embarkation", ["S", "C", "Q"], format_func={"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}.get)
            submitted = st.form_submit_button("Estimate survival")
        if submitted:
            passenger = pd.DataFrame([{"Pclass": pclass, "Sex": sex, "Age": age, "SibSp": sibsp, "Parch": parch, "Fare": fare, "Embarked": embarked}])
            probability = float(model.predict_proba(passenger)[0, 1])
            prediction = int(probability >= .5)
            st.metric("Estimated chance of survival", f"{probability:.1%}")
            if prediction:
                st.success("Survived — the model estimates a higher chance of survival.")
            else:
                st.warning("Did not survive — the model estimates a lower chance of survival.")
