"""Streamlit dashboard for the Lab 3 wine classifier API.

Run (from inside Lab4, with the Lab 3 API running):
    streamlit run dashboard.py
"""
from pathlib import Path

import pandas as pd
import streamlit as st

from src import client
from src.batch import predict_dataframe
from src.wine_data import CLASS_NAMES, FEATURES, feature_ranges, load_dataframe, presets, validate_batch

SAMPLE_CSV = Path(__file__).parent / "data" / "sample_batch.csv"


@st.cache_data
def dataset():
    df = load_dataframe()
    return feature_ranges(df), presets(df)


def sidebar() -> tuple:
    """Backend settings and status. Returns the API URL and whether the model is ready"""
    with st.sidebar:
        st.header("Backend")
        api_url = st.text_input("API URL", value=client.API_URL)

        try:
            health = client.get_health(api_url)
        except client.BackendError as e:
            st.error(f"Offline. {e}")
            return api_url, False

        if not health.get("model_loaded"):
            st.warning("API is online but has no model. Run `python -m src.train` in Lab3 and restart it.")
            return api_url, False

        st.success("API online, model loaded")
        try:
            info = client.get_model_info(api_url)
            st.subheader("Model")
            st.write(f"**{info['model_type']}**, version `{info['version']}`")
            col1, col2 = st.columns(2)
            col1.metric("Test accuracy", f"{info['metrics']['accuracy']:.2f}")
            col2.metric("Test F1", f"{info['metrics']['f1_macro']:.2f}")
            st.caption(f"Scored on {int(info['metrics']['test_samples'])} held-out wines")
        except client.BackendError as e:
            st.warning(f"Couldn't load model info. {e}")
        return api_url, True


def show_prediction(result: dict) -> None:
    col1, col2 = st.columns(2)
    col1.metric("Predicted cultivar", result["class_name"].replace("_", " ").title())
    col2.metric("Confidence", f"{result['confidence']:.0%}")
    if result["confidence"] < 0.6:
        st.warning("Low confidence: this wine sits between cultivars, so treat the prediction with care.")
    probabilities = pd.DataFrame({"probability": result["probabilities"]}).reindex(CLASS_NAMES)
    st.bar_chart(probabilities, horizontal=True)


def single_tab(api_url: str, ready: bool) -> None:
    ranges, preset_values = dataset()
    preset = st.selectbox("Start from", list(preset_values), help="Fills the sliders with average values")
    st.caption("Adjust the 13 chemical measurements, then click Predict.")

    sample = {}
    columns = st.columns(3)
    for i, feature in enumerate(FEATURES):
        limits = ranges[feature]
        # The preset is part of the key, so choosing a new preset resets the sliders
        sample[feature] = columns[i % 3].slider(
            feature.replace("_", " ").capitalize(),
            min_value=round(limits["min"], 2),
            max_value=round(limits["max"], 2),
            value=preset_values[preset][feature],
            key=f"{feature}-{preset}",
        )

    if st.button("Predict", type="primary", disabled=not ready, key="predict"):
        try:
            show_prediction(client.predict(sample, api_url))
        except client.BackendError as e:
            st.error(str(e))

    with st.expander("Request sent to the API"):
        st.json(sample)


def batch_tab(api_url: str, ready: bool) -> None:
    st.caption(f"Upload a CSV with one wine per row and these columns: {', '.join(FEATURES)}.")
    uploaded = st.file_uploader("CSV file", type=["csv"])
    use_sample = st.toggle("Use the sample file instead (10 wines)", value=uploaded is None, key="use_sample")

    source = SAMPLE_CSV if use_sample or uploaded is None else uploaded
    try:
        df = pd.read_csv(source)
    except Exception as e:
        st.error(f"Couldn't read the file: {e}")
        return

    st.dataframe(df, height=200)
    problems = validate_batch(df)
    for problem in problems:
        st.error(problem)

    if st.button(f"Predict {len(df)} wines", type="primary", disabled=bool(problems) or not ready, key="predict_batch"):
        try:
            result = predict_dataframe(df, api_url)
        except client.BackendError as e:
            st.error(str(e))
            return

        st.subheader("Results")
        counts = result["predicted_cultivar"].value_counts().reindex(CLASS_NAMES, fill_value=0)
        col1, col2 = st.columns([1, 2])
        col1.metric("Average confidence", f"{result['confidence'].mean():.0%}")
        col1.metric("Low-confidence rows (< 60%)", int((result["confidence"] < 0.6).sum()))
        col2.bar_chart(counts.rename("wines"))
        st.dataframe(result[["predicted_cultivar", "confidence", *FEATURES]])
        st.download_button("Download results as CSV", result.to_csv(index=False), "predictions.csv", "text/csv")


def main() -> None:
    st.set_page_config(page_title="Wine Cultivar Classifier", layout="wide")
    st.title("Wine Cultivar Classifier")
    st.write("Predicts which of 3 grape cultivars a wine comes from, using the Lab 3 FastAPI model.")

    api_url, ready = sidebar()
    single, batch = st.tabs(["Single wine", "Batch from CSV"])
    with single:
        single_tab(api_url, ready)
    with batch:
        batch_tab(api_url, ready)


main()
