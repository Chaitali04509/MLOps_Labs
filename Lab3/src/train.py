"""Trains a classifier on the Wine dataset and saves it with its metrics.

Usage (from inside Lab3):
    python -m src.train --n-estimators 200
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from src.data import CLASS_NAMES, FEATURES, load_data, split_data

MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "wine_model.joblib"


def train(n_estimators: int = 200, max_depth=None):
    """Train on the training split and score on the held-out test split"""
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "f1_macro": round(f1_score(y_test, y_pred, average="macro"), 4),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
    }
    return model, metrics


def save(model, metrics: dict, path: Path = MODEL_PATH) -> dict:
    """Save the model together with everything the API needs to describe it"""
    trained_at = datetime.now(timezone.utc)
    bundle = {
        "model": model,
        "model_type": type(model).__name__,
        "version": trained_at.strftime("%Y%m%d%H%M%S"),
        "trained_at": trained_at.isoformat(timespec="seconds"),
        "features": FEATURES,
        "classes": CLASS_NAMES,
        "metrics": metrics,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)

    # A readable copy of the metrics, so you don't need Python to check them
    info = {k: v for k, v in bundle.items() if k != "model"}
    path.with_name("metrics.json").write_text(json.dumps(info, indent=2) + "\n")
    return bundle


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the wine classifier")
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--max-depth", type=int, default=0, help="0 = no limit")
    parser.add_argument("--output", type=Path, default=MODEL_PATH)
    args = parser.parse_args(argv)

    model, metrics = train(args.n_estimators, args.max_depth or None)
    bundle = save(model, metrics, args.output)

    print(f"Trained {bundle['model_type']} (n_estimators={args.n_estimators}, max_depth={args.max_depth})")
    print(f"  accuracy  {metrics['accuracy']:.4f}")
    print(f"  f1_macro  {metrics['f1_macro']:.4f}")
    print(f"Saved model version {bundle['version']} to {args.output}")


if __name__ == "__main__":
    main()
