"""Runs the real dashboard script with Streamlit's AppTest, with the API calls faked."""
import pytest
from src import client
from streamlit.testing.v1 import AppTest

MODEL_INFO = {
    "model_type": "RandomForestClassifier", "version": "20261115000000",
    "metrics": {"accuracy": 1.0, "f1_macro": 1.0, "test_samples": 36},
}


def fake_prediction(confidence=0.92):
    rest = round((1 - confidence) / 2, 4)
    return {"label": 1, "class_name": "cultivar_2", "confidence": confidence,
            "probabilities": {"cultivar_1": rest, "cultivar_2": confidence, "cultivar_3": rest}}


@pytest.fixture
def online(monkeypatch):
    monkeypatch.setattr(client, "get_health", lambda url: {"status": "healthy", "model_loaded": True})
    monkeypatch.setattr(client, "get_model_info", lambda url: MODEL_INFO)
    monkeypatch.setattr(client, "predict", lambda sample, url: fake_prediction())
    monkeypatch.setattr(client, "predict_batch",
                        lambda samples, url: [fake_prediction(0.5)] * len(samples))


def run_app():
    return AppTest.from_file("../dashboard.py", default_timeout=30).run()


def test_offline_backend_shows_error_and_disables_predict(monkeypatch):
    def offline(url):
        raise client.BackendError("Can't reach the API")
    monkeypatch.setattr(client, "get_health", offline)

    at = run_app()
    assert not at.exception
    assert "Can't reach the API" in at.sidebar.error[0].value
    assert at.button(key="predict").disabled


def test_backend_without_model_shows_warning(monkeypatch):
    monkeypatch.setattr(client, "get_health", lambda url: {"status": "model_missing", "model_loaded": False})
    at = run_app()
    assert "has no model" in at.sidebar.warning[0].value
    assert at.button(key="predict").disabled


def test_sidebar_shows_model_info(online):
    at = run_app()
    assert not at.exception
    assert [m.value for m in at.sidebar.metric] == ["1.00", "1.00"]


def test_single_prediction(online):
    at = run_app()
    assert len(at.slider) == 13
    at.button(key="predict").click().run()
    assert not at.exception
    assert at.metric[0].value == "Cultivar 2"
    assert at.metric[1].value == "92%"


def test_choosing_a_preset_changes_the_sliders(online):
    at = run_app()
    before = [s.value for s in at.slider]
    at.selectbox[0].select("Typical cultivar_3").run()
    assert [s.value for s in at.slider] != before


def test_batch_prediction_with_sample_file(online):
    at = run_app()
    at.button(key="predict_batch").click().run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Average confidence"] == "50%"
    assert metrics["Low-confidence rows (< 60%)"] == "10"
