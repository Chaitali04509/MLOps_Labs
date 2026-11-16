import pandas as pd
import pytest
import requests
from src import batch, client
from src.wine_data import FEATURES, MAX_BATCH_SIZE, feature_ranges, load_dataframe, presets, validate_batch


class FakeResponse:
    def __init__(self, status_code=200, body=None, text=""):
        self.status_code = status_code
        self._body = body
        self.text = text

    def json(self):
        if self._body is None:
            raise ValueError("not JSON")
        return self._body


@pytest.fixture
def fake_request(monkeypatch):
    calls = []

    def install(response=None, error=None):
        def request(method, url, **kwargs):
            calls.append((method, url, kwargs))
            if error:
                raise error
            return response
        monkeypatch.setattr(requests, "request", request)
        return calls
    return install


def test_get_health_calls_the_right_url(fake_request):
    calls = fake_request(FakeResponse(body={"status": "healthy", "model_loaded": True}))
    assert client.get_health("http://api:8000/")["model_loaded"] is True
    method, url, kwargs = calls[0]
    assert (method, url, kwargs["timeout"]) == ("GET", "http://api:8000/health", client.TIMEOUT)


def test_predict_batch_wraps_samples(fake_request):
    calls = fake_request(FakeResponse(body={"count": 1, "predictions": [{"class_name": "cultivar_1"}]}))
    assert client.predict_batch([{"alcohol": 13}], "http://api") == [{"class_name": "cultivar_1"}]
    assert calls[0][2]["json"] == {"samples": [{"alcohol": 13}]}


def test_connection_error_becomes_backend_error(fake_request):
    fake_request(error=requests.ConnectionError("refused"))
    with pytest.raises(client.BackendError, match="Is the Lab 3 server running"):
        client.get_health("http://api")


@pytest.mark.parametrize(
    "response, message",
    [
        (FakeResponse(422, {"detail": [{"loc": ["body", "ash"], "msg": "Field required"}]}), "422: ash: Field required"),
        (FakeResponse(503, {"detail": "Model not loaded"}), "503: Model not loaded"),
        (FakeResponse(500, None, "Internal Server Error"), "500: Internal Server Error"),
    ],
)
def test_api_errors_are_readable(fake_request, response, message):
    fake_request(response)
    with pytest.raises(client.BackendError, match=message):
        client.predict({"alcohol": 13}, "http://api")


def test_presets_and_ranges_cover_every_feature():
    df = load_dataframe()
    assert len(df) == 178
    ranges = feature_ranges(df)
    for name, values in presets(df).items():
        assert set(values) == set(FEATURES), name
        for f in FEATURES:
            assert ranges[f]["min"] <= values[f] <= ranges[f]["max"] + 0.01


def test_sample_csv_is_valid():
    assert validate_batch(pd.read_csv("data/sample_batch.csv")) == []


def test_validate_batch_reports_missing_columns():
    assert validate_batch(pd.DataFrame({"alcohol": [13.0]})) == [f"Missing columns: {', '.join(FEATURES[1:])}"]


def test_validate_batch_reports_bad_rows_with_csv_line_numbers():
    df = pd.read_csv("data/sample_batch.csv")
    df.loc[1, "ash"] = -1
    df["hue"] = df["hue"].astype(object)  # a CSV with text in a column loads it as text
    df.loc[3, "hue"] = "n/a"
    assert validate_batch(df) == ["Empty, non-numeric or negative values in CSV line(s): 3, 5"]


def test_validate_batch_reports_empty_file():
    assert "The file has no rows" in validate_batch(pd.DataFrame(columns=FEATURES))


def test_predict_dataframe_splits_into_chunks_of_100(monkeypatch):
    sizes = []

    def fake_predict_batch(samples, base_url):
        sizes.append(len(samples))
        return [{"class_name": "cultivar_2", "confidence": 0.9}] * len(samples)

    monkeypatch.setattr(client, "predict_batch", fake_predict_batch)
    df = pd.concat([pd.read_csv("data/sample_batch.csv")] * 25, ignore_index=True)  # 250 rows

    result = batch.predict_dataframe(df, "http://api")
    assert sizes == [MAX_BATCH_SIZE, MAX_BATCH_SIZE, 50]
    assert list(result.columns[-2:]) == ["predicted_cultivar", "confidence"]
    assert len(result) == 250
