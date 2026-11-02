import json

import joblib
from src import train as train_module
from src.data import load_data, split_data
from src.predict import load_model, predict


def test_split_is_fixed_and_stratified():
    X, y = load_data()
    _, X_test_a, _, y_test_a = split_data(X, y)
    _, X_test_b, _, _ = split_data(X, y)
    assert (X_test_a == X_test_b).all()
    assert len(X_test_a) == 36
    assert set(y_test_a) == {0, 1, 2}


def test_train_scores_on_held_out_data():
    _, metrics = train_module.train(n_estimators=20)
    assert metrics["train_samples"] == 142
    assert metrics["test_samples"] == 36
    assert metrics["accuracy"] >= 0.9
    assert metrics["f1_macro"] >= 0.9


def test_cli_saves_model_and_metrics(tmp_path, capsys):
    path = tmp_path / "wine_model.joblib"
    train_module.main(["--n-estimators", "10", "--max-depth", "3", "--output", str(path)])

    bundle = joblib.load(path)
    assert bundle["model"].max_depth == 3
    info = json.loads((tmp_path / "metrics.json").read_text())
    assert info["version"] == bundle["version"]
    assert "model" not in info
    assert "accuracy" in capsys.readouterr().out


def test_predict_returns_probabilities_for_every_class(model_path):
    X, _ = load_data()
    result = predict(load_model(model_path), X[:2].tolist())
    assert len(result) == 2
    assert set(result[0]["probabilities"]) == {"cultivar_1", "cultivar_2", "cultivar_3"}
