"""Feature names, slider ranges and preset wines, taken from the Wine dataset."""
from typing import Dict, List

import pandas as pd
from sklearn.datasets import load_wine

# Same names and order as the Lab 3 API's request body
FEATURES = [
    "alcohol", "malic_acid", "ash", "alcalinity_of_ash", "magnesium", "total_phenols",
    "flavanoids", "nonflavanoid_phenols", "proanthocyanins", "color_intensity", "hue",
    "od280_od315_of_diluted_wines", "proline",
]
CLASS_NAMES = ["cultivar_1", "cultivar_2", "cultivar_3"]
MAX_BATCH_SIZE = 100  # the API's limit per request


def load_dataframe() -> pd.DataFrame:
    X, y = load_wine(return_X_y=True)
    df = pd.DataFrame(X, columns=FEATURES)
    df["cultivar"] = [CLASS_NAMES[i] for i in y]
    return df


def feature_ranges(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Min and max of each feature, used as slider limits"""
    return {f: {"min": float(df[f].min()), "max": float(df[f].max())} for f in FEATURES}


def presets(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Starting values for the sliders: the average wine, and the average wine of each cultivar"""
    result = {"Average wine": df[FEATURES].mean().to_dict()}
    for name, group in df.groupby("cultivar"):
        result[f"Typical {name}"] = group[FEATURES].mean().to_dict()
    return {k: {f: round(float(v), 2) for f, v in values.items()} for k, values in result.items()}


def validate_batch(df: pd.DataFrame) -> List[str]:
    """Return a list of problems with an uploaded CSV. Empty means it's fine"""
    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        return [f"Missing columns: {', '.join(missing)}"]

    problems = []
    if df.empty:
        problems.append("The file has no rows")
    values = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    bad_rows = values.index[values.isna().any(axis=1) | (values < 0).any(axis=1)]
    if len(bad_rows):
        rows = ", ".join(str(i + 2) for i in bad_rows[:10])  # +2: header line and 1-based numbering
        problems.append(f"Empty, non-numeric or negative values in CSV line(s): {rows}")
    return problems
