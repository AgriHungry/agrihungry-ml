# KAMIS collector + service-forecast image (SCRUM-80, SCRUM-116): runtime dependencies only
# (LightGBM/NumPy included), non-root, no secrets baked in.
# Credentials are passed at run time (-e KAMIS_CERT_KEY -e KAMIS_CERT_ID); nothing is pushed.

FROM python:3.13-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.8.22 /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

FROM python:3.13-slim
# LightGBM loads libgomp (OpenMP) at import; python:slim does not ship it.
RUN apt-get update     && apt-get install -y --no-install-recommends libgomp1     && rm -rf /var/lib/apt/lists/*
RUN useradd --system --uid 10001 --no-create-home --home-dir /app --shell /usr/sbin/nologin app
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
# config/ is resolved relative to the working directory (default catalog path).
COPY config ./config
# Build provenance for service-forecast's artifact (`code.git_commit`); optional.
ARG GIT_COMMIT=
ENV AGRIHUNGRY_ML_COMMIT=$GIT_COMMIT
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
USER app
ENTRYPOINT ["agrihungry-ml"]
CMD ["--help"]
