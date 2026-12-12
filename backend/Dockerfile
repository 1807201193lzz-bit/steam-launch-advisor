# Backend image: FastAPI + trained model + RAG + agent.  Build context: the backend/ folder.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # one prediction at a time does not need parallel threads (avoids oversubscription in containers)
    OMP_NUM_THREADS=1

# libgomp1: OpenMP runtime required by LightGBM
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

# app code lives in /app/backend so that app/config.py finds the project root at /app
WORKDIR /app/backend
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app
COPY models ./models
COPY seed ./seed
COPY scripts/__init__.py scripts/seed_db.py ./scripts/

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=120s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"

# Load the documentation vectors into MongoDB if needed (set SEED_DB=0 to skip), then start the API.
# A seeding failure is logged but does not stop the API: predictions work without the database.
CMD ["sh", "-c", "if [ \"${SEED_DB:-1}\" = \"1\" ]; then python -m scripts.seed_db || echo '[seed] failed: documentation search may be unavailable'; fi; exec uvicorn app.main:app --host 0.0.0.0 --port 8000"]
