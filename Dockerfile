# syntax=docker/dockerfile:1
# Service complet dans un conteneur : llama-server (modèle inclus) et l'API FastAPI.
FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64 AS base

# modèle et moteur, versions fixées et empreintes vérifiées
FROM base AS telechargements
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
ARG MODELE=https://huggingface.co/YazidFarez/receipt-distill-qwen2.5-1.5b-gguf/resolve/3a3a6b79f53759193ea4362dab8a85a4bc7cf581/receipt-distill-Q8_0.gguf
ARG MODELE_SHA256=6299c020c125fbe5f6b101b8fd9e3b413bda5e35ba7892b5394270b801ded5a5
RUN mkdir /modele && curl -fsSL --retry 3 -o /modele/eleve.gguf "$MODELE" \
    && echo "$MODELE_SHA256  /modele/eleve.gguf" | sha256sum -c -
# licence du modèle de base, à distribuer avec le modèle dérivé
ARG LICENCE=https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/989aa7980e4cf806f80c7fef2b1adb7bc71aa306/LICENSE
ARG LICENCE_SHA256=832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e
RUN curl -fsSL --retry 3 -o /modele/LICENSE "$LICENCE" \
    && echo "$LICENCE_SHA256  /modele/LICENSE" | sha256sum -c -
ARG LLAMA=https://github.com/ggml-org/llama.cpp/releases/download/b12977/llama-b12977-bin-ubuntu-x64.tar.gz
ARG LLAMA_SHA256=59087e9af2e630a53bc41949c297b69a34d8c2b5aa6b60e1aa1fe11804d0a76b
RUN curl -fsSL --retry 3 -o /tmp/llama.tar.gz "$LLAMA" \
    && echo "$LLAMA_SHA256  /tmp/llama.tar.gz" | sha256sum -c - \
    && mkdir /llama && tar -xzf /tmp/llama.tar.gz -C /llama --strip-components=1

# dépendances du seul service : ni torch, ni transformers, ni datasets
FROM base AS dependances
COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --only-group service --no-python-downloads
COPY src src
RUN uv build --wheel -o /tmp/paquet && uv pip install --no-deps /tmp/paquet/*.whl

FROM base
# bibliothèques attendues par le binaire de llama.cpp
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libssl3 libstdc++6 \
    && rm -rf /var/lib/apt/lists/* && useradd --create-home service
# du plus stable au plus changeant : une modification du code ne renvoie pas le modèle
COPY --from=telechargements /modele /modele
COPY --from=telechargements /llama /llama
COPY --from=dependances /app/.venv /app/.venv
COPY docker/demarrer.sh LICENSE /app/
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1 MOTEUR_URL=http://127.0.0.1:8080 THREADS=2
USER service
EXPOSE 8000
CMD ["bash", "/app/demarrer.sh"]
