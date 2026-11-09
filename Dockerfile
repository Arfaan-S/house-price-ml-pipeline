FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install runtime dependencies first (cached unless requirements change)
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

# Copy code and the training data, then train the model during the build
COPY src/ src/
COPY data/raw/housing.csv data/raw/housing.csv
RUN mkdir -p models reports logs && python -m src.train

# Run as a non-root user; the app only needs to write to logs/
RUN useradd --create-home appuser && chown -R appuser /app/logs
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
