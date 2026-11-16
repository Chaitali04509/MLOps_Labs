# MLOps Labs

My lab submissions for the MLOps course (IE-7374). The labs are based on [raminmohammadi/MLOps](https://github.com/raminmohammadi/MLOps), with my own changes.

| Lab | Topic | What I changed |
|---|---|---|
| [Lab1](Lab1/) | Pytest, Unittest and GitHub Actions | Tests an ML evaluation metrics module and a predictions dataset instead of a calculator. Adds a Python version matrix, coverage and an accuracy quality gate |
| [Lab2](Lab2/) | Automated model training and versioning with GitHub Actions | Rebuilt the pipeline as 4 jobs (test → train → evaluate → promote) with a quality gate, champion/challenger promotion, a model registry, manual runs with inputs and run summaries |
| [Lab3](Lab3/) | Serving an ML model as an API with FastAPI | Wine dataset with a random forest scored on a held-out test set. Model loaded once at startup, class probabilities, batch predictions, model info and health endpoints, input validation, 18 tests, and a workflow that starts the real server and calls it |
| [Lab4](Lab4/) | Streamlit dashboard for a model API | Dashboard for my Lab 3 Wine API instead of the Iris example: slider presets, confidence and probability chart, CSV batch predictions with validation and download, live model info, 19 tests, and an end-to-end workflow that starts both servers |
| [Lab5](Lab5/) | Customer service reply generator with few-shot prompting (OpenAI API) | Completed the graded assignment, then moved the bot into a tested module with 27 offline tests, a Streamlit demo comparing few-shot and zero-shot replies, and a GitHub Actions workflow that grades the bot against the real API with a quality gate |
| [Lab6](Lab6/) | Containerizing the model API and dashboard with Docker | Docker images for my Lab 3 API and Lab 4 dashboard instead of the TensorFlow/Flask example: multi-stage build that trains the model, Docker Compose with health checks, non-root containers, runtime-only dependencies, and 10 tests against the running stack in GitHub Actions |
