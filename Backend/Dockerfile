FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    gcc \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

RUN pip install poetry

COPY pyproject.toml poetry.lock ./

RUN poetry config virtualenvs.create false \
    && poetry install --no-interaction --no-ansi

COPY Backend/ ./

ENV PYTHONPATH=/app

CMD ["sh", "-c", "if [ \"$EMBED_CELERY\" = \"1\" ]; then celery -A app.celery_app worker -B --loglevel=info --concurrency=1 & fi; exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]