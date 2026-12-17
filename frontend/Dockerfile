# Frontend image: Streamlit UI that talks to the backend over HTTP (BACKEND_URL).  Build context: frontend/.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    BACKEND_URL=http://backend:8000

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY app.py api.py ui.py ./
COPY views ./views
COPY .streamlit ./.streamlit
COPY static ./static

RUN useradd --create-home appuser
USER appuser

EXPOSE 8501
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)"

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
