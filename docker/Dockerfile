# Portable env for any Docker host: dependencies only, repo bind-mounted at /workspace (see compose.yaml).
# Build: docker compose build cpu|cuda. VARIANT=cpu and cuda use the locked wheels as-is (PyPI torch).
FROM ghcr.io/astral-sh/uv:0.12.4 AS uv_binary

FROM python:3.11-slim-bookworm AS builder
ARG VARIANT=cpu

RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev linux-libc-dev \
    && rm -rf /var/lib/apt/lists/*
COPY --from=uv_binary /uv /usr/local/bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy \
    PATH=/opt/venv/bin:$PATH BOREAS_RUNTIME=docker
WORKDIR /build
COPY pyproject.toml uv.lock .python-version* ./

RUN set -eu; \
    case "$VARIANT" in \
      cpu|cuda) \
        uv sync --frozen --no-install-project --extra dev ;; \
      *) echo "ERROR: unknown VARIANT=$VARIANT (cpu|cuda)" >&2; exit 1 ;; \
    esac

FROM python:3.11-slim-bookworm
# opencv (imported by pyboreas) needs libxcb.so.1 at runtime
RUN apt-get update && apt-get install -y --no-install-recommends libxcb1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH BOREAS_RUNTIME=docker
WORKDIR /workspace
CMD ["python", "-m", "pytest", "-q"]
