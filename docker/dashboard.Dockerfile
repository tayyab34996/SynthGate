FROM ghcr.io/astral-sh/uv:python3.14-bookworm-slim

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY dashboard ./dashboard
COPY configs ./configs
COPY artifacts ./artifacts

# Install dependencies into the system Python; no venv needed in containers.
RUN uv sync --locked --no-dev --no-install-project
RUN uv pip install -e . --no-deps

EXPOSE 8501

CMD ["uv", "run", "streamlit", "run", "dashboard/app.py", "--server.address", "0.0.0.0"]
