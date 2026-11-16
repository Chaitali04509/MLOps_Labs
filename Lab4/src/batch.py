"""Scores a whole table of wines through the API, 100 rows per request."""
import pandas as pd

from src import client
from src.wine_data import FEATURES, MAX_BATCH_SIZE


def predict_dataframe(df: pd.DataFrame, base_url: str) -> pd.DataFrame:
    """Return the table with predicted_cultivar and confidence columns added"""
    samples = df[FEATURES].astype(float).to_dict(orient="records")

    predictions = []
    for start in range(0, len(samples), MAX_BATCH_SIZE):
        predictions += client.predict_batch(samples[start:start + MAX_BATCH_SIZE], base_url)

    result = df.copy()
    result["predicted_cultivar"] = [p["class_name"] for p in predictions]
    result["confidence"] = [p["confidence"] for p in predictions]
    return result
