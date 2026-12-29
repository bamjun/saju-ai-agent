FROM python:3.11-slim AS builder
WORKDIR /build
COPY backend/requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

FROM python:3.11-slim
WORKDIR /app
COPY --from=builder /install /usr/local
COPY backend/ /app/
COPY data/ /data/
ENV OLLAMA_URL=http://sdt-ollama-class:11434 \
    DATA_DIR=/data \
    DB_DIR=/app/chroma_saju_db \
    PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["uvicorn", "main:api", "--host", "0.0.0.0", "--port", "8000"]
