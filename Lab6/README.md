# Lab 6: Containerizing the Model API and Dashboard with Docker

This lab is based on [Lab 2 of the Docker labs in the MLOps course](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Docker_Labs/Lab2). It packages an ML app into Docker images, trains the model during the image build (a **multi-stage build**), and runs the services together with **Docker Compose**.

The original lab containerizes a TensorFlow Iris model with a Flask page. Mine containerizes **my own [Lab 3](../Lab3/) Wine API and [Lab 4](../Lab4/) Streamlit dashboard**, so the whole app starts with one command:

```bash
docker compose up --build
```

- **Multi-stage API image:** stage 1 trains the model, stage 2 copies only the code and trained model
- **Compose starts the dashboard only after the API is healthy** (model loaded), using health checks
- the dashboard finds the API by **service name** (`http://api:8000`) on the compose network
- containers run as a **non-root user**, with **runtime-only dependencies**
- **10 tests** check the running stack from the outside, in GitHub Actions on every push

All changes are listed in [What I changed and why](#what-i-changed-and-why).

---

## Contents

1. [How it works](#how-it-works)
2. [Project structure](#project-structure)
3. [What you need to install](#what-you-need-to-install)
4. [Run it on your computer](#run-it-on-your-computer)
5. [Test the running stack](#test-the-running-stack)
6. [Run it on GitHub Actions](#run-it-on-github-actions)
7. [What I changed and why](#what-i-changed-and-why)
8. [Troubleshooting](#troubleshooting)

---

## How it works

```
 docker compose up --build
          │
          ├── build wine-api (api.Dockerfile)
          │     stage 1 "train":  install packages, copy Lab3/src, run python -m src.train
          │     stage 2 "serve":  install packages, copy Lab3/src + the trained model from stage 1
          │
          ├── build wine-dashboard (dashboard.Dockerfile)
          │     install packages, copy Lab4 dashboard, src and sample data
          │
          ├── start api ───────────── health check: GET /health says model_loaded
          │        │
          │        └─ healthy ──► start dashboard (API_URL=http://api:8000)
          │                                 │
          ▼                                 ▼
   localhost:8000/docs  ◄── your browser ──►  localhost:8501
```

- **Why train in the build:** the image always contains a model that was trained from the exact code inside it. Nothing has to be trained or copied by hand before the container starts.
- **Why two stages:** the serving image gets only the trained model from the training stage. If training later needs extra tools or data, they stay out of the image that runs in production.
- **Build context:** both Dockerfiles are built from the repository root so they can copy `Lab3/` and `Lab4/`. Each has its own `.dockerignore` that sends Docker **only** the files it needs, never `venv/` folders, tests or git history.

---

## Project structure

```
MLOps_Labs/
├── .github/workflows/
│   └── lab6_docker.yml                  # builds both images, starts the stack and tests it
├── Lab3/src/                            # API code (copied into the API image)
├── Lab4/                                # dashboard code (copied into the dashboard image)
└── Lab6/
    ├── README.md
    ├── docker-compose.yml               # runs both services together
    ├── api.Dockerfile                   # multi-stage: train, then serve
    ├── api.Dockerfile.dockerignore      # only Lab3/src and the requirements file are sent to Docker
    ├── dashboard.Dockerfile
    ├── dashboard.Dockerfile.dockerignore
    ├── requirements-api.txt             # runtime packages only, pinned
    ├── requirements-dashboard.txt
    ├── requirements-test.txt            # for running the tests on your computer
    ├── pytest.ini
    └── tests/
        └── test_stack.py                # 10 tests against the running containers
```

---

## What you need to install

| Tool | Version | Why |
|---|---|---|
| **Docker Desktop** (macOS/Windows) or **Docker Engine + Compose plugin** (Linux) | Docker 24+ and Compose v2 | to build and run the containers |
| **Python** | 3.11+ | only to run the tests |

- **macOS / Windows:** install [Docker Desktop](https://www.docker.com/products/docker-desktop/) and open it. Wait until it says **Engine running**.
- **Linux:** follow <https://docs.docker.com/engine/install/> and add the Compose plugin.

Check that it works:

```bash
docker --version
docker compose version
```

You don't need to install the Python packages for the API or the dashboard. They're installed inside the images.

---

## Run it on your computer

```bash
git clone https://github.com/Chaitali04509/MLOps_Labs.git
cd MLOps_Labs/Lab6
docker compose up --build
```

The first build takes a few minutes because packages are downloaded. Later builds reuse Docker's cache. When you see the dashboard's log line `You can now view your Streamlit app`, open:

- **Dashboard:** <http://localhost:8501>. The sidebar says **API online, model loaded**.
- **API docs:** <http://localhost:8000/docs>

Press **Ctrl+C** to stop, then remove the containers with:

```bash
docker compose down
```

**Useful commands**

| Command | What it does |
|---|---|
| `docker compose up --build -d --wait` | Start in the background and return once both containers are healthy |
| `docker compose ps` | Show the containers and their health |
| `docker compose logs -f api` | Follow the API's logs |
| `API_PORT=8001 DASHBOARD_PORT=8502 docker compose up --build` | Use other ports on your computer, e.g. if 8000 is already in use |

---

## Test the running stack

The tests check the containers from the outside, the way a user or another service would:

```bash
docker compose up --build -d --wait

python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements-test.txt
pytest -v

docker compose down
```

If you started the stack on other ports, run `API_PORT=8001 DASHBOARD_PORT=8502 pytest -v`.

Expected: `10 passed`.

| Test | What it checks |
|---|---|
| Model trained inside the image | `/model/info` returns the random forest and its test accuracy |
| API predicts from the host | `POST /predict` returns `cultivar_1` for the first wine in the dataset |
| API rejects bad input | A negative value gets `422` |
| Dashboard is served | Streamlit's health endpoint answers `ok` |
| Dashboard reaches the API over the compose network | Inside the dashboard container, the API is reached at `http://api:8000` |
| No root user (×2) | Both containers run as `appuser` |
| Health checks pass (×2) | Docker reports both containers as `healthy` |
| Small API image | `/app` holds only `model`, `src` and the requirements file, and pytest is not installed |

---

## Run it on GitHub Actions

The workflow runs on every push or pull request that changes `Lab6/` or the Lab 3 and Lab 4 code that goes into the images. You can also start it from **Actions → Lab6 - Docker Compose Stack → Run workflow**.

It builds both images, starts the stack and waits until both containers are healthy, runs the 10 tests, adds the image sizes to the run page, and stops the stack. If a step fails, the container logs are printed.

---

## What I changed and why

| Original lab | My version | Why |
|---|---|---|
| TensorFlow model on Iris, served by a Flask page | **My Lab 3 FastAPI Wine API** and **Lab 4 Streamlit dashboard** | A different dataset, model and app, built from my own earlier labs |
| One app container | **Two services**: API and dashboard, each with its own image | Front end and model server can be updated and scaled separately |
| Compose starts the server as soon as training finishes | **Health checks**. The dashboard starts only when the API reports the model is loaded | No dashboard errors during startup |
| Compose uses plain `python:3.10-slim` and runs `pip install` every time a container starts | Compose **builds images** from the Dockerfiles. Packages are installed once, at build time | Containers start in seconds, and work without internet access |
| Model passed between containers through a shared volume | Model trained in **stage 1** of the API image and copied into **stage 2** | The image is self-contained and always matches its code |
| Runs as root | Runs as **`appuser`** | Limits the damage if the app is ever compromised |
| Installs every package in `requirements.txt` | **Separate runtime requirements** for each image, with no test tools | Smaller images and fewer packages to keep updated |
| No `.dockerignore` | **Per-Dockerfile `.dockerignore`** that allows only the needed files | Fast builds, and local `venv/` folders never end up in an image |
| Port 80, hard-coded | Ports 8000 and 8501, changeable with `API_PORT` and `DASHBOARD_PORT` | Works alongside other apps on your computer |
| `python:3.10`, unpinned packages | `python:3.11-slim`, **pinned versions** | Smaller base image and the same build every time |
| No tests | **10 tests** against the running stack, including the network between containers and the non-root user | Proves the containers work together, not just that they build |
| No CI | **GitHub Actions** builds, starts and tests the stack on every change | Breaking changes in Lab 3 or Lab 4 are caught here too |

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Cannot connect to the Docker daemon` | Docker Desktop isn't running. Open it and wait for **Engine running** |
| `Bind for 0.0.0.0:8000 failed: port is already allocated` | Something else (for example the Lab 3 server) is using the port. Stop it, or use `API_PORT=8001 DASHBOARD_PORT=8502 docker compose up --build` |
| `dependency failed to start: container ... is unhealthy` | The API couldn't load the model. See why with `docker compose logs api` |
| Dashboard sidebar says **Offline** | Check `docker compose ps`. Both containers should be `healthy` |
| Changes to Lab 3 or Lab 4 code don't show up | Rebuild with `docker compose up --build`. Without `--build`, the old images are reused |
| Tests fail with `Stack not running` | Start the stack first with `docker compose up --build -d --wait`, and pass the same ports to pytest |
| Running out of disk space | Remove unused images and build cache with `docker system prune` |
