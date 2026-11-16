"""Checks the running docker compose stack from the outside, like a user would.

Start the stack first, then run from inside Lab6:
    docker compose up --build -d --wait
    pytest -v
"""
import os
import subprocess

import pytest
import requests

API_URL = f"http://localhost:{os.getenv('API_PORT', '8000')}"
DASHBOARD_URL = f"http://localhost:{os.getenv('DASHBOARD_PORT', '8501')}"

# First wine of the dataset, a cultivar_1
SAMPLE = {
    "alcohol": 14.23, "malic_acid": 1.71, "ash": 2.43, "alcalinity_of_ash": 15.6,
    "magnesium": 127, "total_phenols": 2.8, "flavanoids": 3.06, "nonflavanoid_phenols": 0.28,
    "proanthocyanins": 2.29, "color_intensity": 5.64, "hue": 1.04,
    "od280_od315_of_diluted_wines": 3.92, "proline": 1065,
}


def compose(*args) -> str:
    result = subprocess.run(["docker", "compose", *args], capture_output=True, text=True, check=True)
    return result.stdout.strip()


@pytest.fixture(scope="session", autouse=True)
def stack_is_running():
    try:
        requests.get(f"{API_URL}/health", timeout=5)
    except requests.ConnectionError:
        pytest.exit(f"Stack not running at {API_URL}. Run `docker compose up --build -d --wait` first.", returncode=1)


def test_model_was_trained_inside_the_image():
    info = requests.get(f"{API_URL}/model/info", timeout=5).json()
    assert info["model_type"] == "RandomForestClassifier"
    assert info["metrics"]["accuracy"] >= 0.9


def test_api_predicts_from_the_host():
    body = requests.post(f"{API_URL}/predict", json=SAMPLE, timeout=5).json()
    assert body["class_name"] == "cultivar_1"


def test_api_rejects_bad_input():
    assert requests.post(f"{API_URL}/predict", json={"alcohol": -1}, timeout=5).status_code == 422


def test_dashboard_is_served():
    assert requests.get(f"{DASHBOARD_URL}/_stcore/health", timeout=5).text == "ok"


def test_dashboard_reaches_api_over_compose_network():
    # Runs inside the dashboard container, using the service name `api`, not localhost
    out = compose("exec", "-T", "dashboard", "python", "-c",
                  "from src import client; print(client.API_URL, client.get_health()['model_loaded'])")
    assert out == "http://api:8000 True"


@pytest.mark.parametrize("service", ["api", "dashboard"])
def test_containers_do_not_run_as_root(service):
    assert compose("exec", "-T", service, "whoami") == "appuser"


@pytest.mark.parametrize("service", ["api", "dashboard"])
def test_containers_are_healthy(service):
    container = compose("ps", "-q", service)
    status = subprocess.run(["docker", "inspect", "-f", "{{.State.Health.Status}}", container],
                            capture_output=True, text=True, check=True).stdout.strip()
    assert status == "healthy"


def test_api_image_has_no_test_tools_or_virtualenv():
    out = compose("exec", "-T", "api", "sh", "-c", "pip show pytest >/dev/null 2>&1 && echo has-pytest; ls /app")
    assert "has-pytest" not in out
    assert out.split() == ["model", "requirements-api.txt", "src"]
