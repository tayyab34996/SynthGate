FROM python:3.14-slim

WORKDIR /app

# Only copy what the API needs to serve requests.
COPY pyproject.toml README.md ./
COPY src ./src
COPY api ./api
COPY configs ./configs

# Install only the lightweight serving dependencies - no training stack.
RUN pip install --no-cache-dir \
    "fastapi>=0.115" \
    "uvicorn>=0.30" \
    "pandas>=2.2" \
    "pydantic>=2.0" \
    "python-dotenv>=1.0" \
    "pyyaml>=6.0" \
    "pandera>=0.26" \
    && pip install --no-cache-dir -e . --no-deps

EXPOSE 8000

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
