FROM ghcr.io/astral-sh/uv:python3.14-bookworm-slim

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY api ./api
COPY configs ./configs

# Install dependencies into the system Python; no venv needed in containers.
RUN uv sync --locked --no-dev --no-install-project
RUN uv pip install -e . --no-deps

EXPOSE 8000

CMD ["uv", "run", "uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
