# Production Deployment Guide — RallyForm Practice Coach

RallyForm Practice Coach is configured for **Agent Runtime** on Google Cloud (container-based backend) with **Terraform**, **GitHub Actions CI/CD (Workload Identity Federation)**, **Cloud Trace + Prompt-Response Logging**, **Vertex AI Memory Bank topics**, and a **versioned GCS bucket** backing persistent practice history (`RALLYFORM_DATA_BUCKET`).

---

## Production Files Overview

| Path | Purpose |
|---|---|
| `Dockerfile` | Production Python 3.12 container image (`uv sync --frozen --no-dev`, `RALLYFORM_DB_PATH=/tmp/rallyform.db`, `/healthz` probe, port `8080`). |
| `.gcloudignore` | Excludes `.git`, `.venv`, local `data/*.db`, and build artifacts from container source uploads. |
| `deployment/terraform/single-project/` | Single-project Terraform provisioning: Agent Runtime (`service.tf`), IAM & Agent Identity (`iam.tf`), logs & versioned practice-data GCS buckets (`storage.tf`), Cloud Trace / BigQuery / GCS Prompt-Response Logging (`telemetry.tf`), and project variables (`vars/env.tfvars`). |
| `deployment/terraform/cicd/` | Multi-environment Staging + Production Terraform: GitHub Actions Workload Identity Federation (`wif.tf`), GitHub repo secrets/variables + `production` environment (`github.tf`), CI/CD runner SA (`service_accounts.tf`), per-environment Agent Runtime (`service.tf`), buckets (`storage.tf`), and telemetry (`telemetry.tf`). |
| `deployment/terraform/shared/` | Shared BigQuery schema (`genai_logs_schema.json`), completions view SQL (`completions.sql`), and initial Terraform placeholder archive (`dummy_source.b64`). |
| `.github/workflows/pr_checks.yaml` | Pull-request checks: Terraform validate (`single-project` + `cicd`), `ruff`, `ty`, `codespell`, unit tests, and live integration tests. |
| `.github/workflows/staging.yaml` | Merge-to-`main` CD: deploys to Staging Agent Runtime, runs Locust load tests (`tests/load_test/load_test.py`), exports reports to GCS, then invokes `deploy-to-prod.yaml`. |
| `.github/workflows/deploy-to-prod.yaml` | Production CD gated on the GitHub `production` environment (enable required reviewers in repo Settings → Environments → `production`). |
| `app/app_utils/memory_config.py` | Vertex AI Memory Bank managed + custom `badminton_practice_profile` topic definitions for Agent Runtime cross-session memory. |

---

## Option A: Single-Project Deployment (Fastest Path)

> **Important:** Run `agents-cli infra single-project --apply` **before** `agents-cli deploy` when using Terraform-managed observability and GCS-backed practice storage (do not apply Terraform after an imperative deploy).

1. **Confirm your GCP project & region** in `deployment/terraform/single-project/vars/env.tfvars` (`project_id`, `region`).
2. **Provision Terraform infrastructure** (GCS logs bucket, versioned `practice_data_bucket`, BigQuery telemetry dataset + sinks, IAM roles, and Agent Runtime shell):
   ```bash
   agents-cli infra single-project --apply --project <YOUR_GCP_PROJECT_ID>
   ```
3. **Preview the deployment (dry run):**
   ```bash
   agents-cli deploy --dry-run --no-confirm-project --project <YOUR_GCP_PROJECT_ID>
   ```
4. **Deploy the container to Agent Runtime:**
   ```bash
   agents-cli deploy --no-confirm-project --project <YOUR_GCP_PROJECT_ID> \
     --update-env-vars="RALLYFORM_DB_PATH=/tmp/rallyform.db,RALLYFORM_DATA_BUCKET=<YOUR_GCP_PROJECT_ID>-rallyform-coach-data,RALLYFORM_LOG_JSON=true"
   ```
   *(If the deploy takes >5 minutes, run `agents-cli deploy --status` to check progress.)*

---

## Option B: Multi-Environment Staging → Production CI/CD (GitHub Actions + WIF)

1. **Authenticate GitHub CLI and GCP:**
   ```bash
   gh auth login
   gcloud auth application-default login
   ```
2. **Fill in staging/prod project IDs and GitHub owner** in `deployment/terraform/cicd/vars/env.tfvars`, or pass them directly to `agents-cli infra cicd`:
   ```bash
   agents-cli infra cicd \
     --staging-project YOUR_STAGING_PROJECT \
     --prod-project YOUR_PROD_PROJECT \
     --repository-name rallyform-coach \
     --region us-east1
   ```
   *(Add `--create` if the GitHub repository does not exist yet.)*
3. **Enable manual production approval** in GitHub:
   - Go to **Repository Settings → Environments → `production` → Required reviewers** and add approvers.
4. **Push to `main`** to trigger Staging deploy → Locust load test → gated Production deploy.

---

## Post-Deployment Verification & Observability

1. **Query the deployed Agent Runtime:**
   ```bash
   # Read remote_agent_runtime_id from deployment_metadata.json
   agents-cli run \
     --url "https://us-east1-aiplatform.googleapis.com/v1/<REMOTE_AGENT_RUNTIME_ID>" \
     --mode adk \
     "I have 20 minutes solo to improve my backhand short serve."
   ```
2. **Verify container health & A2A agent card via the `/api` passthrough:**
   - Health: `https://us-east1-aiplatform.googleapis.com/reasoningEngines/v1/<REMOTE_AGENT_RUNTIME_ID>/api/healthz`
   - A2A Card: `https://us-east1-aiplatform.googleapis.com/reasoningEngines/v1/<REMOTE_AGENT_RUNTIME_ID>/api/a2a/app/.well-known/agent-card.json`
3. **Verify Cloud Trace & Prompt-Response Logging:**
   - Traces: **Cloud Console → Trace → Trace explorer** (filter by `rallyform-coach`)
   - Completions:
     ```bash
     bq query --use_legacy_sql=false \
       "SELECT * FROM \`<PROJECT_ID>.rallyform_coach_telemetry.completions_view\` LIMIT 10"
     ```
4. **Rollback:**
   - **CI/CD (recommended):** revert the commit on `main` and push to redeploy through staging → production.
   - **Direct:** checkout the previous known-good commit and re-run `agents-cli deploy --no-confirm-project`.
