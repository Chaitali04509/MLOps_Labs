"""Loads the saved model and turns its output into readable predictions."""
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np


def load_model(path: Path) -> dict:
    """Load the bundle saved by train.py (model + features, classes and metrics)"""
    return joblib.load(path)


def predict(bundle: dict, rows: List[List[float]]) -> List[Dict]:
    """Predict a class for each row, with the probability of every class"""
    probabilities = bundle["model"].predict_proba(np.asarray(rows, dtype=float))
    classes = bundle["classes"]

    results = []
    for probs in probabilities:
        label = int(probs.argmax())
        results.append({
            "label": label,
            "class_name": classes[label],
            "confidence": round(float(probs[label]), 4),
            "probabilities": {name: round(float(p), 4) for name, p in zip(classes, probs)},
        })
    return results
