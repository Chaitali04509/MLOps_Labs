import pytest
from src.data import CLASS_NAMES, FEATURES, load_data, split_data
from src.main import EXAMPLE_SAMPLE, MAX_BATCH_SIZE, WineSample


def test_schema_fields_match_training_features():
    assert list(WineSample.model_fields) == FEATURES


def test_root_points_to_docs(client):
    assert client.get("/").json()["docs"] == "/docs"


def test_health_reports_model_loaded(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy", "model_loaded": True}


def test_model_info(client):
    info = client.get("/model/info").json()
    assert info["model_type"] == "RandomForestClassifier"
    assert info["features"] == FEATURES
    assert info["classes"] == CLASS_NAMES
    assert info["metrics"]["accuracy"] >= 0.9


def test_predict_example_sample(client):
    response = client.post("/predict", json=EXAMPLE_SAMPLE)
    assert response.status_code == 200
    body = response.json()
    # The example is the first row of the dataset, which is cultivar_1
    assert body["label"] == 0
    assert body["class_name"] == "cultivar_1"
    assert body["confidence"] == max(body["probabilities"].values())
    assert sum(body["probabilities"].values()) == pytest.approx(1.0, abs=1e-3)


def test_field_order_in_json_does_not_matter(client):
    reversed_sample = dict(reversed(list(EXAMPLE_SAMPLE.items())))
    assert client.post("/predict", json=reversed_sample).json() == client.post("/predict", json=EXAMPLE_SAMPLE).json()


def test_batch_predictions_are_accurate_on_test_set(client):
    X, y = load_data()
    _, X_test, _, y_test = split_data(X, y)
    samples = [dict(zip(FEATURES, row)) for row in X_test.tolist()]

    body = client.post("/predict/batch", json={"samples": samples}).json()
    assert body["count"] == len(samples)
    correct = sum(p["label"] == label for p, label in zip(body["predictions"], y_test))
    assert correct / len(samples) >= 0.9


@pytest.mark.parametrize(
    "change",
    [
        {"alcohol": None},              # missing value
        {"alcohol": -1},                # negative
        {"alcohol": "a lot"},           # not a number
    ],
)
def test_invalid_sample_returns_422(client, change):
    sample = {**EXAMPLE_SAMPLE, **change}
    sample = {k: v for k, v in sample.items() if v is not None}
    assert client.post("/predict", json=sample).status_code == 422


def test_missing_field_returns_422(client):
    sample = {k: v for k, v in EXAMPLE_SAMPLE.items() if k != "proline"}
    response = client.post("/predict", json=sample)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "proline"]


@pytest.mark.parametrize("size", [0, MAX_BATCH_SIZE + 1])
def test_batch_size_limits(client, size):
    assert client.post("/predict/batch", json={"samples": [EXAMPLE_SAMPLE] * size}).status_code == 422


def test_without_model_returns_503(client_without_model):
    assert client_without_model.get("/health").json() == {"status": "model_missing", "model_loaded": False}
    for response in [client_without_model.get("/model/info"),
                     client_without_model.post("/predict", json=EXAMPLE_SAMPLE)]:
        assert response.status_code == 503
        assert "python -m src.train" in response.json()["detail"]
