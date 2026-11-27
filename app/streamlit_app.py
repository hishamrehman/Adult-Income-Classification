"""app/streamlit_app.py - minimal web interface for the Adult Income model.

The app does NOT load the model itself: it talks to the FastAPI service over HTTP, exactly
as an external client would.
  * GET  {API_URL}/model-info -> test metrics, top-5 features, allowed input values
  * POST {API_URL}/predict    -> prediction for the values typed into the form

Run locally (API must be running first, see api/main.py):
    streamlit run app/streamlit_app.py
The API address comes from the API_URL environment variable (default http://localhost:8000).
"""
import os

import altair as alt
import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="Adult Income Predictor", page_icon="💼", layout="wide")
st.title("💼 Adult Income Predictor")
st.caption("Predicts whether a person earns more than $50,000 per year, from 1994 US census "
           "attributes (UCI Adult dataset). The prediction is made by a FastAPI service.")


@st.cache_data(ttl=300)
def get_model_info():
    """Ask the API for metrics, top features and the valid input values (cached for 5 min)."""
    response = requests.get(f"{API_URL}/model-info", timeout=10)
    response.raise_for_status()
    return response.json()


try:
    info = get_model_info()
except requests.RequestException as exc:
    st.error(f"Cannot reach the API at {API_URL}. Start it with `uvicorn api.main:app --port 8000` "
             f"or set the API_URL environment variable.\n\nDetails: {exc}")
    st.stop()

# ---------------------------- Sidebar: model performance --------------------------------
with st.sidebar:
    st.header("Model performance")
    st.write(f"**Model:** {info['model_name']}  \n(`{info['final_estimator']}`)")
    m = info["test_metrics"]
    c1, c2 = st.columns(2)
    c1.metric("Test ROC-AUC", f"{m['roc_auc']:.3f}")
    c2.metric("Test accuracy", f"{m['accuracy']:.3f}")
    c1.metric("Precision", f"{m['precision']:.3f}")
    c2.metric("Recall", f"{m['recall']:.3f}")
    st.caption(f"Measured on {info['test_set_size']:,} held-out people (adult.test). "
               f"Selected by: {info['selection_rule']}.")

    st.header("Top 5 most important features")
    top = pd.DataFrame(info["top_features"])                     # columns: feature, importance
    chart = alt.Chart(top).mark_bar(color="#2e7d32").encode(
        x=alt.X("importance:Q", title="importance"),
        y=alt.Y("feature:N", sort="-x", title=None),             # largest importance on top
        tooltip=["feature", alt.Tooltip("importance:Q", format=".4f")])
    st.altair_chart(chart, use_container_width=True)
    st.dataframe(top.set_index("feature").style.format({"importance": "{:.4f}"}), use_container_width=True)
    st.caption("Importance = drop in test ROC-AUC when that input is randomly shuffled "
               "(permutation importance).")
    st.caption(f"API: {API_URL}")

# ---------------------------- Main area: input form -------------------------------------
cats = info["inputs"]["categorical"]
nums = info["inputs"]["numeric"]


def pick(label, field, default):
    options = cats[field]
    return st.selectbox(label, options, index=options.index(default) if default in options else 0)


st.subheader("Enter a person's details")
with st.form("person"):
    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.number_input("Age", min_value=17, max_value=100, value=38)
        sex = pick("Sex", "sex", "Male")
        race = pick("Race", "race", "White")
        native_country = pick("Native country", "native_country", "United-States")
    with col2:
        education = pick("Education", "education", "Bachelors")
        workclass = pick("Work class", "workclass", "Private")
        occupation = pick("Occupation", "occupation", "Prof-specialty")
        hours_per_week = st.number_input("Hours per week", min_value=1, max_value=99, value=40)
    with col3:
        marital_status = pick("Marital status", "marital_status", "Married-civ-spouse")
        relationship = pick("Relationship", "relationship", "Husband")
        capital_gain = st.number_input("Capital gain ($)", min_value=0, max_value=nums["capital_gain"]["max"], value=0)
        capital_loss = st.number_input("Capital loss ($)", min_value=0, max_value=nums["capital_loss"]["max"], value=0)
    submitted = st.form_submit_button("Predict income", type="primary")

if submitted:
    payload = {"age": int(age), "workclass": workclass, "education": education,
               "marital_status": marital_status, "occupation": occupation, "relationship": relationship,
               "race": race, "sex": sex, "capital_gain": int(capital_gain), "capital_loss": int(capital_loss),
               "hours_per_week": int(hours_per_week), "native_country": native_country}
    try:
        r = requests.post(f"{API_URL}/predict", json=payload, timeout=15)
        r.raise_for_status()
        result = r.json()
    except requests.RequestException as exc:
        st.error(f"Prediction request failed: {exc}")
    else:
        p = result["probability_gt_50k"]
        if result["label"] == 1:
            st.success(f"### Predicted income: **> $50K**  \nProbability of > $50K: **{p:.1%}**")
        else:
            st.info(f"### Predicted income: **≤ $50K**  \nProbability of > $50K: **{p:.1%}**")
        st.progress(min(max(p, 0.0), 1.0), text=f"P(> $50K) = {p:.3f} (decision threshold {result['threshold']})")
        st.caption("The model was trained with class balancing (>50K is the minority class), which favours "
                   "recall; read the number as a risk score for ranking rather than an exact probability.")
        with st.expander("Request sent to the API / raw JSON response"):
            st.json({"request": payload, "response": result})
