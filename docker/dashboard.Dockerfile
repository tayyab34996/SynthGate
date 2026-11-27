FROM python:3.14-slim

WORKDIR /app

# Only copy what the dashboard needs to display results.
COPY pyproject.toml README.md ./
COPY src ./src
COPY dashboard ./dashboard
COPY configs ./configs
COPY artifacts ./artifacts

# Install only the lightweight display dependencies - no training stack.
RUN pip install --no-cache-dir \
    "streamlit>=1.40" \
    "pandas>=2.2" \
    "pydantic>=2.0" \
    "python-dotenv>=1.0" \
    "pyyaml>=6.0" \
    "pandera>=0.26" \
    && pip install --no-cache-dir -e . --no-deps

EXPOSE 8501

CMD ["streamlit", "run", "dashboard/app.py", "--server.address", "0.0.0.0"]
