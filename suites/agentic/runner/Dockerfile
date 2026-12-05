FROM python:3.12-slim
RUN pip install --no-cache-dir pytest==8.4.2 && apt-get update && apt-get install -y --no-install-recommends git ripgrep ca-certificates && rm -rf /var/lib/apt/lists/*
