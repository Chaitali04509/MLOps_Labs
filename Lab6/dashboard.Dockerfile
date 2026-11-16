# Streamlit dashboard (Lab 4).
# Build context is the repository root, so the Lab 4 code can be copied:
#   docker build -f Lab6/dashboard.Dockerfile -t wine-dashboard .

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app
COPY Lab6/requirements-dashboard.txt .
RUN pip install --no-cache-dir -r requirements-dashboard.txt

COPY Lab4/dashboard.py .
COPY Lab4/src ./src
COPY Lab4/data ./data

RUN useradd --create-home appuser
USER appuser

EXPOSE 8501

HEALTHCHECK --interval=10s --timeout=3s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

CMD ["streamlit", "run", "dashboard.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
