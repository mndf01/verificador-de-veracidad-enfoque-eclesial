# Imagen de producción del verificador (API + panel admin).
#
# Incluye torch CPU (el modelo SBERT se descarga en el primer arranque y se
# cachea en un volumen para no re-descargarlo).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/data/hf-cache \
    SENTENCE_TRANSFORMERS_HOME=/app/data/hf-cache

WORKDIR /app

# Dependencias de sistema mínimas para chromadb / pillow / pdf.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential curl \
    && rm -rf /var/lib/apt/lists/*

# torch CPU primero (evita la variante CUDA, ~2 GB).
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml ./
COPY config.py config.toml ./
COPY src ./src
COPY main.py verificador.py ./

RUN pip install --no-cache-dir -e .

# Usuario sin privilegios.
RUN useradd -m -u 10001 verificador && mkdir -p /app/data && chown -R verificador:verificador /app
USER verificador

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "src.api.servidor:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
