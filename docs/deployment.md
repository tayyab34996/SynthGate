# Deployment and rollback runbook

## Local run

1. Copy `.env.example` to `.env` and add DagsHub credentials.
2. Run `uv sync --locked --extra dev`.
3. Run `uv run dvc repro`.
4. Start the API with `uv run uvicorn api.app:app --host 0.0.0.0 --port 8000`.
5. Start the dashboard with `uv run streamlit run dashboard/app.py`.

## Docker Compose run

1. Run `docker compose -f docker/compose.yaml up --build`.
2. Open `http://localhost:8000/health` for the API.
3. Open `http://localhost:8501` for the dashboard.

## Railway (Cloud Deployment)

1. Connect the GitHub repository (`tayyab34996/SynthGate`) in Railway.
2. Create two services in the same Railway project:
   - **API service:** set Builder to **Dockerfile** and Dockerfile Path to `docker/api.Dockerfile` (binds to `${PORT:-8000}`).
   - **Dashboard service:** set Builder to **Dockerfile** and Dockerfile Path to `docker/dashboard.Dockerfile` (binds to `${PORT:-8501}`).
3. Add the DagsHub / MLflow environment variables from `.env.example` to both services and generate public domains under **Settings → Networking**.

## Azure VM

1. Create an Ubuntu VM (e.g., `Standard_B2s` or `Standard_D2s_v3`) and allow ports 22, 8000, 8501, and 5000 only where required.
2. Enable auto-shutdown and a budget alert in the Azure Portal to protect student credits.
3. Install Docker and Docker Compose on the VM, clone the repository into `~/SynthGate`, and create `~/SynthGate/.env` (never commit `.env` to Git).
4. Confirm DVC can access the DagsHub remote before starting jobs.
5. To enable automatic CD from GitHub Actions on `main`, set repository variable `AZURE_DEPLOY_ENABLED=true` and add secrets `AZURE_VM_HOST`, `AZURE_VM_USER`, and `AZURE_VM_SSH_KEY`.

## Rollback

1. Stop new promotions.
2. Identify the previous approved model version in MLflow.
3. Call `rollback_model` with that version.
4. Run `uv run dvc repro` and `uv run pytest -q`.
5. Restart the API and dashboard services.
