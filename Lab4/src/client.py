"""Talks to the Lab 3 wine classifier API."""
import os
from typing import Dict, List

import requests

API_URL = os.getenv("API_URL", "http://localhost:8000")
TIMEOUT = 10


class BackendError(Exception):
    """The API can't be reached or returned an error"""


def _format_detail(detail) -> str:
    # FastAPI validation errors are a list like [{"loc": ["body", "ash"], "msg": "..."}]
    if isinstance(detail, list):
        return "; ".join(f"{'.'.join(str(p) for p in e.get('loc', [])[1:])}: {e.get('msg')}" for e in detail)
    return str(detail)


def _request(method: str, path: str, base_url: str, **kwargs):
    try:
        response = requests.request(method, f"{base_url.rstrip('/')}{path}", timeout=TIMEOUT, **kwargs)
    except requests.RequestException as e:
        raise BackendError(f"Can't reach the API at {base_url}. Is the Lab 3 server running?") from e

    if response.status_code != 200:
        try:
            detail = _format_detail(response.json().get("detail", response.text))
        except ValueError:
            detail = response.text
        raise BackendError(f"API returned {response.status_code}: {detail}")
    return response.json()


def get_health(base_url: str = API_URL) -> Dict:
    return _request("GET", "/health", base_url)


def get_model_info(base_url: str = API_URL) -> Dict:
    return _request("GET", "/model/info", base_url)


def predict(sample: Dict[str, float], base_url: str = API_URL) -> Dict:
    return _request("POST", "/predict", base_url, json=sample)


def predict_batch(samples: List[Dict[str, float]], base_url: str = API_URL) -> List[Dict]:
    return _request("POST", "/predict/batch", base_url, json={"samples": samples})["predictions"]
