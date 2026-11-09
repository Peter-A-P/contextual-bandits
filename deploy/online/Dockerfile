# The decision service for the latency measurement (PLAN.md section 2.8). Built from the
# committed tree on the rented machine; nothing from data/ or .env goes in.
FROM python:3.13-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends git libgomp1 \
 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.12.13 /uv /bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY configs ./configs
RUN uv sync --frozen --no-dev --extra online
ENV FAIRSHARE_FEATURES=12
EXPOSE 8000
CMD ["uv", "run", "--no-sync", "fairshare", "serve"]
