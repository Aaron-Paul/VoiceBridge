FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3.11 python3.11-venv python3-pip \
      ffmpeg curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1

WORKDIR /app

# Optional dev-only CA bundle (gitignored). On a corporate network with a
# TLS-inspecting proxy, pip/requests/huggingface_hub won't trust pypi.org or
# huggingface.co until the proxy's root CA is in the container's trust store.
# `ca-bundle.pem` is dumped from the host's Windows cert store; pairing it
# with an always-present file in the COPY line means the build still works
# on machines without the bundle (judges, CI), where the glob matches nothing.
COPY pyproject.toml ca-bundle.pem* /tmp/certs/
RUN if [ -f /tmp/certs/ca-bundle.pem ]; then \
      cat /tmp/certs/ca-bundle.pem >> /etc/ssl/certs/ca-certificates.crt && \
      echo "merged $(grep -c 'BEGIN CERT' /tmp/certs/ca-bundle.pem) corp CA certs"; \
    fi && rm -rf /tmp/certs
ENV REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt \
    SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt \
    CURL_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt \
    PIP_CERT=/etc/ssl/certs/ca-certificates.crt

COPY pyproject.toml ./
RUN python -m pip install --upgrade pip setuptools wheel \
    && python -m pip install .

COPY server ./server
COPY client ./client
COPY scripts ./scripts

ENV MODELS_DIR=/models \
    HF_HOME=/models/hf \
    PORT=8000
EXPOSE 8000

CMD ["uvicorn", "server.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
