FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY assistant/ assistant/
COPY evaluation/ evaluation/
COPY handbook/ handbook/
COPY scripts/ scripts/
COPY prices.toml .

RUN useradd --create-home app && mkdir data && chown app data
USER app
EXPOSE 8080

# The ingestion skips unchanged documents, so it can run at each start.
CMD ["sh", "-c", "python -m assistant.ingestion.run && exec uvicorn --factory assistant.api.app:create_app --host 0.0.0.0 --port 8080 --no-access-log"]
