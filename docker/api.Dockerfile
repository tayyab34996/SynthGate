FROM python:3.14-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY api ./api
COPY configs ./configs
COPY artifacts ./artifacts

# Install all serve-time dependencies.
# torch/sdv/ctgan are training-only and not imported by api.app at runtime.
RUN pip install --no-cache-dir \
    "fastapi>=0.115" \
    "uvicorn>=0.30" \
    "pandas>=2.2" \
    "pydantic>=2.0" \
    "pydantic-settings>=2.0" \
    "python-dotenv>=1.0" \
    "pyyaml>=6.0" \
    "pandera>=0.26" \
    "scikit-learn>=1.5" \
    "mlflow-skinny>=3.0" \
    "numpy>=2.0" \
    && pip install --no-cache-dir -e . --no-deps

EXPOSE 8000

CMD ["sh", "-c", "uvicorn api.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
