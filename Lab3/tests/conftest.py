import pytest
from fastapi.testclient import TestClient
from src.main import app
from src.train import save, train


@pytest.fixture(scope="session")
def model_path(tmp_path_factory):
    # A small model trained once for the whole test run, kept out of model/
    model, metrics = train(n_estimators=20)
    path = tmp_path_factory.mktemp("model") / "wine_model.joblib"
    save(model, metrics, path)
    return path


@pytest.fixture
def client(model_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    with TestClient(app) as c:  # `with` runs the startup code that loads the model
        yield c


@pytest.fixture
def client_without_model(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    with TestClient(app) as c:
        yield c
