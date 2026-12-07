# Stage 1 (builder): install the dependencies of the application
FROM python:3.13-slim AS builder

RUN pip install --no-cache-dir uv

WORKDIR /app

COPY pyproject.toml uv.lock ./

# --frozen: exact versions of uv.lock, --no-dev: without pytest, pylint, black...
RUN uv sync --frozen --no-dev --no-install-project


# Stage 2 (runtime): only the installed dependencies and the code of the API
FROM python:3.13-slim AS runtime

ENV PATH="/app/.venv/bin:$PATH" \
    PORT=8000

WORKDIR /app

RUN useradd --create-home appuser

COPY --from=builder /app/.venv /app/.venv
COPY mylib ./mylib
COPY api ./api
COPY templates ./templates
COPY model ./model

USER appuser

EXPOSE 8000

# The slim image has no curl, so python is used to call /health
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["sh", "-c", "exec uvicorn api.api:app --host 0.0.0.0 --port $PORT"]
