FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend.py run.py framework.md ./
COPY static/ ./static/

RUN mkdir -p data/users data/scores

EXPOSE 8000

ENV PYTHONUNBUFFERED=1

CMD python -m uvicorn backend:app --host 0.0.0.0 --port ${PORT:-8000}
