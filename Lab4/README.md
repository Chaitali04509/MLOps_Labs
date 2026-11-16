# Lab 4: Streamlit Dashboard for a Model API

This lab is based on the [Streamlit lab of the MLOps course](https://github.com/raminmohammadi/MLOps/tree/main/Labs/API_Labs/Streamlit_Labs). It builds a web dashboard with [Streamlit](https://streamlit.io/) that sends data to a model API and shows the predictions, so people can use a model without writing code.

The original lab is an Iris dashboard for the course's Iris API. Mine is a dashboard for **my own [Lab 3](../Lab3/) Wine API**:

- **13 sliders** with real ranges from the dataset, and **presets** that fill them with a typical wine of each cultivar
- shows the **predicted cultivar, confidence and a probability chart**, and warns when confidence is low
- **batch tab:** upload a CSV, check it for errors, predict every row, see a summary and **download the results**
- **sidebar:** API status plus the model's version and test scores, read from the API
- **19 tests**, including one that clicks through the dashboard against the real running API in GitHub Actions

All changes are listed in [What I changed and why](#what-i-changed-and-why).

---

## Contents

1. [How it works](#how-it-works)
2. [Project structure](#project-structure)
3. [Set up the project](#set-up-the-project)
4. [Run it on your computer](#run-it-on-your-computer)
5. [Run it on GitHub Actions](#run-it-on-github-actions)
6. [What I changed and why](#what-i-changed-and-why)
7. [Troubleshooting](#troubleshooting)

---

## How it works

```
  browser                  Lab 4: Streamlit dashboard              Lab 3: FastAPI server
 ─────────                ────────────────────────────            ──────────────────────
 move sliders ──────────►  build the request ──────── POST /predict ──────►  model
 or upload a CSV ───────►  check the CSV, split it ── POST /predict/batch ─►  model
                           into chunks of 100
 see results  ◄──────────  charts, table, download  ◄──── JSON predictions ──┘
                           sidebar status  ◄──────── GET /health, GET /model/info
```

The dashboard never loads the model itself. It only calls the API, which is how a front end and a model server are separated in real deployments.

---

## Project structure

```
MLOps_Labs/
├── .github/workflows/
│   └── lab4_streamlit_dashboard.yml   # tests, then end-to-end with the real Lab 3 API
└── Lab4/
    ├── README.md
    ├── dashboard.py              # the Streamlit app
    ├── requirements.txt          # pinned package versions
    ├── pytest.ini
    ├── data/
    │   └── sample_batch.csv      # 10 wines from Lab 3's held-out test set, for the batch demo
    ├── src/
    │   ├── client.py             # calls the API and turns errors into readable messages
    │   ├── wine_data.py          # feature names, slider ranges, presets, CSV checks
    │   └── batch.py              # predicts a table in chunks of 100 rows
    └── tests/
        ├── test_client_and_data.py   # 12 tests: API client, presets, CSV checks, chunking
        ├── test_dashboard.py         # 6 tests: runs the real dashboard with the API faked
        └── test_e2e.py               # 1 test: clicks through the dashboard with the real API
```

---

## Set up the project

You need **Python 3.11 to 3.13** and the [Lab 3](../Lab3/) API. Each lab has its own virtual environment.

```bash
git clone https://github.com/Chaitali04509/MLOps_Labs.git
cd MLOps_Labs

# Lab 3: the API
cd Lab3
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -m src.train
deactivate

# Lab 4: the dashboard
cd ../Lab4
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Packages (pinned in `requirements.txt`): streamlit 1.66.1, requests 2.34.2, pandas 3.1.1, scikit-learn 1.9.1, numpy 2.4.6, pytest 9.2.0, pytest-cov 7.1.0.

---

## Run it on your computer

You need **two terminals**: one for the API and one for the dashboard.

**Terminal 1: start the Lab 3 API**

```bash
cd MLOps_Labs/Lab3
source venv/bin/activate
uvicorn src.main:app --reload
```

**Terminal 2: start the dashboard**

```bash
cd MLOps_Labs/Lab4
source venv/bin/activate
streamlit run dashboard.py
```

Your browser opens <http://localhost:8501>.

**Try it:**

1. The sidebar should say **API online, model loaded** and show the model's test accuracy and F1.
2. **Single wine tab:** choose **Typical cultivar_3** under **Start from**, then click **Predict**. You get the predicted cultivar, its confidence and a probability chart.
3. Move a few sliders and predict again to see how the prediction changes.
4. **Batch from CSV tab:** with **Use the sample file** on, click **Predict 10 wines**. You get the average confidence, a count per cultivar, the results table and a **Download results as CSV** button. To use your own file, turn the toggle off and upload a CSV with the same columns as `data/sample_batch.csv`.

To point the dashboard at an API somewhere else, change **API URL** in the sidebar or start it with `API_URL=http://host:port streamlit run dashboard.py`.

**Run the tests**

```bash
pytest -v --cov=src
```

Expected: `18 passed, 1 skipped`. The skipped one is the end-to-end test. To run it too, keep the Lab 3 API running and use:

```bash
E2E=1 pytest tests/test_e2e.py -v
```

---

## Run it on GitHub Actions

The workflow runs on every push or pull request that changes `Lab4/` or the Lab 3 API code, and can be started from **Actions → Lab4 - Streamlit Dashboard → Run workflow**.

| Job | What it does |
|---|---|
| **1. Unit and dashboard tests** | Runs the tests on Python 3.11, 3.12 and 3.13 with the API faked. Fails if coverage drops below 90% |
| **2. End-to-end with the real Lab 3 API** | Trains the Lab 3 model, starts the real API and the real dashboard, then clicks through the dashboard. Checks that the batch predictions for the 10 sample wines match their true cultivars |

A successful run has 4 green checks.

---

## What I changed and why

| Original lab | My version | Why |
|---|---|---|
| Iris (4 features), calls the course's Iris API | Wine (13 features), calls **my Lab 3 API** | A different dataset and model, and the dashboard builds on my own previous lab |
| Sliders start at the minimum value | Sliders start at the **average wine**, with **presets** for a typical wine of each cultivar | Starts from realistic inputs, and shows quickly how predictions change |
| Shows only the class name | Shows the **class, confidence and a probability chart**, with a **low-confidence warning** under 60% | Users can see how sure the model is, not just its answer |
| One prediction at a time; JSON upload of a single sample | **Batch tab:** CSV upload, checks for missing columns and bad values (with line numbers), predictions in chunks of 100, a summary, a per-class chart and a **CSV download** | Scores many wines at once, the way a real user would |
| Checks if the model is ready by looking for a `.pkl` file on disk | Asks the API (`/health`), and shows the model's version and test scores from `/model/info` | The dashboard works even when the API runs on another machine |
| API URL hard-coded | Set in the sidebar or with the `API_URL` environment variable | The same dashboard can be pointed at a local or deployed API |
| Errors shown as a generic "Backend error" toast | Clear messages, e.g. `API returned 422: ash: Input should be greater than or equal to 0`, and the Predict buttons are disabled while the API is offline | Users know what went wrong and how to fix it |
| All code in one file | API client, data helpers and batch logic in `src/`, the page in `dashboard.py` | Each part can be tested on its own |
| No tests | **19 tests**: the API client, CSV checks and chunking, the dashboard itself through Streamlit's `AppTest`, and an end-to-end test with the real API | Changes to the API or the dashboard that break the other are caught |
| No CI | **GitHub Actions** with unit tests on 3 Python versions and an end-to-end job that starts both servers | Proves the two labs work together |

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Sidebar says **Offline. Can't reach the API** | Start the Lab 3 API in another terminal (see [Run it on your computer](#run-it-on-your-computer)). Check that **API URL** matches the port it runs on |
| Sidebar says **API is online but has no model** | In Lab 3, run `python -m src.train`, then restart the API |
| `ModuleNotFoundError: No module named 'src'` | Run `streamlit run dashboard.py` from inside `Lab4/` |
| Batch tab shows **Missing columns** | Your CSV's column names must match `data/sample_batch.csv` exactly |
| Batch tab shows **non-numeric or negative values in CSV line(s)** | Fix those lines. Line numbers match what you see in a text editor, with the header as line 1 |
| `Port 8501 is already in use` | Another Streamlit app is running. Stop it, or use `streamlit run dashboard.py --server.port 8502` |
