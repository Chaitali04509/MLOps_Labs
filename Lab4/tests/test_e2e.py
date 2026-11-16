"""End-to-end test against a real, running Lab 3 API. Skipped unless E2E=1.

    E2E=1 API_URL=http://localhost:8000 pytest tests/test_e2e.py -v
"""
import os

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

pytestmark = pytest.mark.skipif(os.getenv("E2E") != "1", reason="needs a running Lab 3 API (set E2E=1)")

# True cultivars of the 10 wines in data/sample_batch.csv (rows from Lab 3's held-out test set)
SAMPLE_LABELS = ["cultivar_1", "cultivar_3", "cultivar_1", "cultivar_2", "cultivar_2",
                 "cultivar_1", "cultivar_1", "cultivar_2", "cultivar_2", "cultivar_3"]


def test_dashboard_with_live_api():
    at = AppTest.from_file("../dashboard.py", default_timeout=60).run()
    assert not at.exception
    assert at.sidebar.success[0].value == "API online, model loaded"

    at.selectbox[0].select("Typical cultivar_3").run()
    at.button(key="predict").click().run()
    assert at.metric[0].value == "Cultivar 3"

    at.button(key="predict_batch").click().run()
    results = at.dataframe[-1].value
    assert isinstance(results, pd.DataFrame)
    assert list(results["predicted_cultivar"]) == SAMPLE_LABELS
