FROM python:3.14-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY dashboard ./dashboard
COPY configs ./configs
COPY artifacts ./artifacts

# Install all serve-time dependencies.
# torch/ctgan are training-only and not imported by dashboard/app.py at runtime.
RUN pip install --no-cache-dir \
    "streamlit>=1.40" \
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

EXPOSE 8501

CMD ["sh", "-c", "streamlit run dashboard/app.py --server.address 0.0.0.0 --server.port ${PORT:-8501} --server.headless true"]
