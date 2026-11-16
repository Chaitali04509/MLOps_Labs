# Wine classifier API (Lab 3) in a multi-stage build.
# Build context is the repository root, so the Lab 3 code can be copied:
#   docker build -f Lab6/api.Dockerfile -t wine-api .

# ---- Stage 1: train the model --------------------------------------------
FROM python:3.11-slim AS train

WORKDIR /app
COPY Lab6/requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY Lab3/src ./src
RUN python -m src.train


# ---- Stage 2: serve it ----------------------------------------------------
FROM python:3.11-slim AS serve

# Logs show up immediately in `docker compose logs`, and no .pyc files are written
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app
COPY Lab6/requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Only the code and the trained model are copied from stage 1, not its build leftovers
COPY Lab3/src ./src
COPY --from=train /app/model ./model

# Don't run as root inside the container
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

# python:slim has no curl, so the health check uses Python
HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import json, urllib.request; assert json.load(urllib.request.urlopen('http://localhost:8000/health'))['model_loaded']"

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
