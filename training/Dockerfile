FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git build-essential && \
    rm -rf /var/lib/apt/lists/*

ENV METAMON_CACHE_DIR=/app/models
ENV PYTHONUNBUFFERED=1

# CPU-only torch first (skip 2GB CUDA download)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Install our fork (fixed packaging, relaxed version checks)
RUN pip install --no-cache-dir "metamon @ git+https://github.com/vyasgiridhar/metamon.git"

# Inference server deps
RUN pip install --no-cache-dir fastapi uvicorn[standard]

# Copy inference code
COPY inference_server.py model.py obs_bridge.py /app/

EXPOSE 8002

CMD ["python", "inference_server.py", "--host", "0.0.0.0", "--port", "8002", "--cpu"]
