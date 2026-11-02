# Lab 3: Customer Service Reply Generator with Few-Shot Prompting

This lab is based on the [graded Fine Tuning assignment of the MLOps course](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Model_Development/Fine%20Tuning). It builds a bot that writes customer service replies with the OpenAI API. The bot is given a few example replies written in the same tone (**few-shot prompting**), so its answers stay consistent with the company's style while still fitting each customer's message.

I completed the assignment notebook and then turned the bot into a small, tested application:

- a **reusable Python module** (`src/customer_service_bot.py`) used by the notebook's tests, the demo app and the pipeline
- a **Streamlit demo** that compares **few-shot and zero-shot** replies side by side
- **27 offline unit tests** that use a fake OpenAI client, so they run without an API key or cost
- a **GitHub Actions workflow** that runs the tests on every push and, on manual runs, grades the bot against the real API with a **quality gate**

All changes are listed in [What I changed and why](#what-i-changed-and-why).

---

## Contents

1. [How it works](#how-it-works)
2. [Project structure](#project-structure)
3. [What you need](#what-you-need)
4. [Set up the project](#set-up-the-project)
5. [Run it on your computer](#run-it-on-your-computer)
6. [Run it on GitHub Actions](#run-it-on-github-actions)
7. [What I changed and why](#what-i-changed-and-why)
8. [Troubleshooting](#troubleshooting)

---

## How it works

```
 customer message + category + tone
                 │
        ┌────────▼────────┐
        │ 1. Validate     │  empty message, unknown category or unknown tone → ValueError
        └────────┬────────┘  (checked before any API call, so bad input costs nothing)
        ┌────────▼────────┐
        │ 2. Pick examples│  up to 2 examples from the category, preferring the requested tone
        └────────┬────────┘
        ┌────────▼────────┐
        │ 3. Build prompt │  tone, guidelines, the examples, then the customer's message
        └────────┬────────┘  (zero-shot mode leaves the examples out)
        ┌────────▼────────┐
        │ 4. Call OpenAI  │  chat completions, temperature 0.4, max 300 tokens,
        └────────┬────────┘  30 s timeout, 2 retries. Errors are logged and raised
                 ▼
               reply
```

- **Categories (5):** `refund`, `technical_support`, `general_inquiry`, plus `billing` and `order_status`, which I added.
- **Tones (6):** `professional`, `friendly`, `formal`, `empathetic`, plus `apologetic` and `concise`, which I added.
- **Model:** `gpt-4o-mini` by default. Set `OPENAI_MODEL` to use another one.

---

## Project structure

```
MLOps_Labs/
├── .github/workflows/
│   └── lab3_customer_service_bot.yml   # the pipeline (GitHub only reads workflows from the repo root)
└── Lab3/
    ├── README.md
    ├── Assignment.ipynb                # the completed graded assignment
    ├── app.py                          # Streamlit demo
    ├── requirements.txt                # pinned package versions
    ├── pytest.ini                      # tells pytest to run only tests/test_bot.py
    ├── .env.example                    # copy to .env and add your API key
    ├── src/
    │   ├── customer_service_bot.py     # the bot
    │   └── grade.py                    # runs the course test bench with the real API + quality gate
    └── tests/
        ├── test_bot.py                 # my offline unit tests
        └── test_methods.py             # the course's grading test bench (unchanged)
```

---

## What you need

| Tool | Version | Why |
|---|---|---|
| **Git** | any recent version | to download the code and push changes |
| **Python** | **3.11** recommended (3.10 to 3.13 work) | to run the code |
| **OpenAI API key** | an account with billing set up | for the notebook, the demo and live grading. **Not** needed for the unit tests |

Get an API key at <https://platform.openai.com/api-keys>. With `gpt-4o-mini`, a full live grading run costs well under one cent.

Python packages (installed in a later step, pinned in `requirements.txt`):

| Package | Version |
|---|---|
| openai | 3.42.1 |
| python-dotenv | 1.2.4 |
| streamlit | 1.66.1 |
| ipykernel | 7.4.0 |
| pytest | 9.2.0 |
| pytest-cov | 7.1.0 |

---

## Set up the project

**1. Download the code**

```bash
git clone https://github.com/Chaitali04509/MLOps_Labs.git
cd MLOps_Labs/Lab3
```

**2. Create and activate a virtual environment**

```bash
python3 -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

**3. Install the dependencies**

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**4. Add your API key.** Copy the example file and paste your key into it:

```bash
cp .env.example .env            # Windows: copy .env.example .env
```

```
OPENAI_API_KEY=sk-...
```

`.env` is listed in the repository's `.gitignore`, so your key is never committed. Never paste the key into the notebook or any other tracked file.

---

## Run it on your computer

Run every command from inside the `Lab3` folder with the virtual environment active.

**Step 1: Run the unit tests (no API key needed)**

```bash
pytest -v --cov=src
```

Expected: `27 passed`, with coverage above 90%.

**Step 2: Run the assignment notebook**

Open `Assignment.ipynb`, choose the `venv` Python as the kernel, and run all cells. The last cell prints the bot's replies to 4 sample messages and the course test bench's score.

**Step 3: Grade the bot with the real API**

```bash
python -m src.grade --min-score 90
```

This runs the course's test bench (`tests/test_methods.py`) against `src/customer_service_bot.py`. It prints a score for each of the 4 components and fails with exit code 1 if the overall score is below `--min-score`.

**Step 4: Start the demo**

```bash
streamlit run app.py
```

Your browser opens <http://localhost:8501>. Pick a category and tone, enter a customer message and click **Generate reply**. With **Compare with zero-shot** ticked, the few-shot and zero-shot replies are shown side by side, and **Prompt sent to the model** shows the exact prompt.

---

## Run it on GitHub Actions

**1. Add your API key as a secret** (only needed for live grading):
**Settings → Secrets and variables → Actions → New repository secret**, name `OPENAI_API_KEY`.

Optional: to use a different model, add a repository **variable** (not a secret) named `OPENAI_MODEL`.

**2. Start the workflow**

| Trigger | What happens |
|---|---|
| **Push to `main`** that changes a file in `Lab3/` | Job 1 runs the offline tests on Python 3.10, 3.11 and 3.12 with a 90% coverage minimum. No API calls |
| **Pull request to `main`** | Same as a push |
| **Manual run** | **Actions → Lab3 - Customer Service Bot → Run workflow**. Runs job 1, then job 2 grades the bot with the real API and fails if the score is below `min_score` |

Live grading runs only on manual runs, so pushes and pull requests never spend API credits, and forks never need your secret.

**What a successful run looks like:** job 1 shows 3 green checks (one per Python version). On a manual run, job 2 is green and the run page shows a table with the score of each test bench component and the overall score. If the score is below `min_score`, job 2 fails with `QUALITY GATE FAILED`.

---

## What I changed and why

### The assignment (`Assignment.ipynb`)

| TODO | What I did |
|---|---|
| Initialize the OpenAI client | `OpenAI(...)` with a 30 s timeout and 2 retries |
| Add more tones | Added `apologetic` and `concise` |
| Add 1 or 2 more categories | Added `billing` and `order_status`, with 2 examples each written in the new tones |
| Write a detailed prompt with few-shot examples | Prompt with the tone, 5 writing guidelines (acknowledge the issue, explain next steps, ask only for needed information, don't invent policies, stay under 150 words), the examples and the customer's message |
| Validate inputs | `ValueError` for an empty or whitespace message, unknown category or unknown tone, checked before the API call |
| Get the response from OpenAI | Chat completions call with `temperature=0.4` and `max_completion_tokens=300` |
| API key | Loaded from `.env` with `python-dotenv` instead of being typed into the notebook |

### Beyond the assignment

| Original lab | My version | Why |
|---|---|---|
| Bot exists only inside a notebook | **Module** `src/customer_service_bot.py` | The same code is used by the tests, the demo and the pipeline |
| The OpenAI client is created inside the class | The client can be **passed in** | Tests use a fake client, so they're fast, free and don't need a key |
| Tests need a real API key and cost money | **27 offline pytest tests** covering validation, example selection, prompt building, API errors and empty replies | They can run on every push |
| Only few-shot prompting | **Zero-shot mode** (`use_examples=False`) | Shows how much the examples change the reply |
| No interface | **Streamlit demo** with side-by-side few-shot vs zero-shot replies and the prompt | Lets anyone try the bot without reading code |
| Test bench is run by hand in the notebook | **`src/grade.py`** runs it from the command line with a **quality gate** and writes a results table to the GitHub run page | Turns the course's grader into an automated check |
| No CI | **GitHub Actions workflow**: offline tests on 3 Python versions on every push, live grading on manual runs | Catches broken code automatically without spending API credits on every push |
| Model is hard-coded | `OPENAI_MODEL` setting (default `gpt-4o-mini`) | Switch models without changing code |
| Empty reply from the API is returned silently | Raises `RuntimeError` | A blank reply is never shown to a customer |

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `AssertionError: Set OPENAI_API_KEY in the .env file` in the notebook | Create `Lab3/.env` from `.env.example` and paste your key. Restart the notebook kernel afterwards |
| `OPENAI_API_KEY is not set` from `src.grade` | Same fix. Run the command from inside `Lab3/` so `.env` is found |
| `openai.AuthenticationError` / `401` | The key is wrong or was revoked. Create a new one |
| `openai.RateLimitError` / `429` with `insufficient_quota` | Your OpenAI account has no credit. Add billing at <https://platform.openai.com/settings/organization/billing> |
| `ModuleNotFoundError: No module named 'src'` or `'tests'` | Run commands from inside `Lab3/`, and use `python -m src.grade`, not `python src/grade.py` |
| Test bench `response_generation` score below 100 | The bench checks for exact words such as "apology", "process" and "steps". A good reply that says "I apologize" instead of "apology" loses 10 points. This is expected, so the default quality gate is 90, not 100 |
| Job 2 doesn't run | It runs only on **manual** runs with **run_live_test** ticked |
| Job 2 fails at "Check that the API key secret exists" | Add the `OPENAI_API_KEY` repository secret (see [Run it on GitHub Actions](#run-it-on-github-actions)) |
