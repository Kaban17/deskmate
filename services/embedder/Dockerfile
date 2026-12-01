FROM python:3.14-slim

ENV PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/cache/fastembed

RUN useradd --system --create-home --uid 10001 embedder \
    && mkdir -p /cache/fastembed \
    && chown -R embedder:embedder /cache

WORKDIR /app
COPY pyproject.toml ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir .

COPY app.py ./

USER embedder
EXPOSE 8001
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8001"]
