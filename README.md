# RallyForm Practice Coach

**RallyForm Practice Coach** is a runnable badminton practice coaching MVP for recreational players built with **Google ADK 2.0 (`Workflow` graph API)** and `agents-cli`.

It implements a **multi-agent ADK 2.0 specialist graph** with **strategic multi-tier Gemini model routing** (`intent_router_agent` → `session_planner_agent` / `result_logger_agent` / `progress_analyst_agent`), **active PII redaction & secret scrubbing** across user inputs, model outputs, traces, and SQLite notes, and **deterministic Python guardrails** enforcing drill eligibility, time limits (including warm-up and rest), score validation, human-in-the-loop confirmation before persistence, and comparable-only progress history.

---

## Project Layout (Easy to Locate)

```text
rallyform-coach/
├── app/
│   ├── agent.py                  # Multi-agent ADK 2.0 Workflow graph (router + 3 specialists + deterministic pre/post guards) + App
│   ├── model_router.py           # Strategic 3-tier Gemini model routing (fast / standard / reasoning) + before_model_callback
│   ├── pii.py                    # Active PII & secret redaction engine (emails, phones, SSNs, Luhn cards, IPs, API keys/tokens)
│   ├── tools.py                  # Typed ADK tools: find_drills, get_recent_results, propose_and_validate_plan, draft/confirm result
│   ├── data/drills.json          # Curated 12-drill JSON catalog (short-serve & footwork, solo & partner)
│   ├── catalog.py                # Catalog loader, equipment synonym normalization, deterministic eligibility filter
│   ├── validation.py             # Deterministic Python validation (time budget, partner/equipment rules, score bounds, idempotency keys)
│   ├── storage.py                # Persistent SQLite repository (optional GCS sync via RALLYFORM_DATA_BUCKET, UNIQUE idempotency_key)
│   ├── memory.py                 # Session constraint merging, EventsCompactionConfig, PreloadMemoryTool + after_agent_callback
│   ├── observability.py          # OpenTelemetry spans + active PII-scrubbing CoachObservabilityPlugin (BasePlugin) + /api/traces
│   ├── schemas.py                # Shared Pydantic v2 models
│   ├── api.py                    # RallyForm REST endpoints (/healthz, /api/coach/chat, /api/drills, /api/results/*, /api/progress, /api/traces, /coach)
│   ├── static/coach.html         # Minimal local 3-tab UI (Practice Plan, Log Results, Progress) served by FastAPI
│   ├── fast_api_app.py           # Unified FastAPI server (ADK /dev-ui + /run_sse + A2A + Reasoning Engine + RallyForm routes)
│   └── app_utils/                # Shared session/artifact/memory services, Memory Bank topics, A2A routes, Reasoning Engine adapter
├── tests/
│   ├── unit/                     # Deterministic credential-less tests (routing, PII scrubbing, catalog, storage, deployment readiness)
│   ├── integration/              # Live ADK 2.0 multi-turn replanning, restart personalization, and E2E server tests
│   └── eval/                     # `agents-cli eval run` dataset, LLM-as-judge metric, and deterministic tool/guardrail metric
├── .github/workflows/            # GitHub Actions CI/CD (pr_checks.yaml, staging.yaml, deploy-to-prod.yaml)
├── deployment/terraform/         # Agent Runtime Terraform + Cloud Trace / Prompt-Response Logging (telemetry.tf) + versioned data bucket
└── Dockerfile                    # Production container image
```

---

## How a User Message Flows Through the System (Learning Walkthrough)

Understanding the exact path from a player's message through PII scrubbing, multi-agent routing, model tier selection, tool execution, validation, and persistence:

```text
User Message ("My partner canceled and I only have 15 minutes now.")
   │
   ▼
1. Entry Surface + Active Input Scrubbing (`app/api.py`, `app/observability.py`, `app/pii.py`)
   • `CoachObservabilityPlugin.on_user_message_callback` actively redacts emails, phones, SSNs,
     Luhn-valid cards, IPs, and API keys BEFORE session storage or LLM invocation, recording
     `rallyform.pii.*` attributes on OpenTelemetry spans.
   │
   ▼
2. ADK 2.0 Pre-Node — `load_session_context` (`app/agent.py`)
   • Loads `session_constraints`, `active_plan`, `pending_result_draft`, and compact SQLite history
     briefings (`short_serve` and `footwork`) into `{session_context_summary}`.
   │
   ▼
3. Multi-Agent Intake Router + Strategic Model Routing (`intent_router_agent` -> `dispatch_route`)
   • `intent_router_agent` (FAST tier: `gemini-3.5-flash-lite`, `output_schema=IntentRoute`) classifies
     intent (`plan_session` | `log_result` | `progress_query`) and complexity (`simple` | `complex`).
   • `dispatch_route` (`app/agent.py` + `app/model_router.py`) applies deterministic state guardrails
     and picks both the specialist branch and the Gemini model tier:
       - `progress_query` -> `progress_analyst_agent` (`fast` tier: `gemini-3.5-flash-lite`)
       - `log_result`     -> `result_logger_agent`    (`standard` tier: `gemini-3.8-flash`)
       - `plan_session`   -> `session_planner_agent`  (`standard` for baseline plans; dynamically
                             escalated via `before_model_callback` to `reasoning` tier
                             `gemini-3.1-pro-preview` for mid-session replanning, equipment
                             exclusions, or history-driven personalization)
   │
   ▼
4. Specialist Tool Execution & Deterministic Guardrails (`app/tools.py`, `app/validation.py`, `verify_and_emit_plan`)
   • Specialists call typed tools (`get_recent_results`, `find_drills`, `propose_and_validate_plan`,
     `draft_practice_result`, `confirm_practice_result`).
   • All 3 branches converge into `verify_and_emit_plan` (`app/agent.py`), which re-validates
     duration (warm-up + drills + rest <= budget), equipment, and partner rules in Python.
   • `CoachObservabilityPlugin.after_model_callback` actively scrubs model outputs before delivery.
   │
   ▼
5. Confirmed, Idempotent, Scrubbed Persistence (`app/validation.py` + `app/storage.py`)
   • Result entries are parsed, PII-scrubbed, and validated (`21/20` rejected) as unconfirmed drafts.
   • Explicit human confirmation writes to SQLite under `UNIQUE(idempotency_key)` (safe retries)
     and syncs to GCS when `RALLYFORM_DATA_BUCKET` is configured in production.
```

---

## Configuration of the Five Core Pillars

| Pillar | Where It Lives | What Is Configured |
|---|---|---|
| **Context & Memory** | `app/memory.py`, `app/storage.py`, `app/app_utils/services.py`, `app/app_utils/memory_config.py` | Within-session `ctx.state` constraint merging for replanning; token-based `EventsCompactionConfig` (`FAST_MODEL` summarizer); `PreloadMemoryTool()` + `after_agent_callback=generate_memories_callback` + Vertex AI Memory Bank topic config; durable SQLite + production GCS sync (`RALLYFORM_DATA_BUCKET`). |
| **Tool & Interface Design** | `app/data/drills.json`, `app/tools.py`, `app/api.py`, `app/static/coach.html` | 12 curated short-serve & footwork drills (solo & partner); 5 strictly-typed ADK tools; FastAPI REST API (`/healthz`, `/api/coach/chat`, `/api/drills`, `/api/results/*`, `/api/progress`, `/api/traces`), minimal local UI at `/coach`, ADK `/dev-ui`, and A2A `/a2a/app`. |
| **Orchestration & Logic** | `app/agent.py`, `app/model_router.py`, `app/catalog.py`, `app/validation.py` | **Multi-agent ADK 2.0 `Workflow`** (`intent_router_agent` + `dispatch_route` → `session_planner_agent` / `result_logger_agent` / `progress_analyst_agent` → `verify_and_emit_plan`); **strategic 3-tier Gemini model routing** (`fast` / `standard` / `reasoning` via `before_model_callback`); deterministic Python validation & HITL result confirmation. |
| **Observability & Tracing** | `app/pii.py`, `app/observability.py`, `app/fast_api_app.py`, `deployment/terraform/*/telemetry.tf` | **Active PII & secret redaction** across user inputs, model outputs, tool arguments, JSON logs, OTel spans, and SQLite notes; OpenTelemetry tracer + `CoachObservabilityPlugin(BasePlugin)` + `GET /api/traces`; Cloud Trace (`otel_to_cloud`) and Prompt-Response Logging in Terraform. |
| **Infrastructure & CI/CD** | `Dockerfile`, `deployment/terraform/`, `.github/workflows/`, `deployment/README.md` | Production Agent Runtime `Dockerfile` (with `/healthz` check), single-project & multi-env CI/CD Terraform (IAM, WIF, telemetry, versioned `practice_data_bucket`), and GitHub Actions (`pr_checks.yaml` with Terraform validate + lint + tests, `staging.yaml` + Locust load tests, `deploy-to-prod.yaml`). |

---

## Quick Start & Launch

### 1. Prerequisites
- Python `3.11+` and [`uv`](https://docs.astral.sh/uv/getting-started/installation/)
- `agents-cli` (`uv tool install google-agents-cli`)
- Credentials in `.env`:
  - **Gemini platform (ADC, default):** set `GOOGLE_CLOUD_PROJECT=<your-project-id>`, `GOOGLE_GENAI_USE_ENTERPRISE=true`, `GOOGLE_CLOUD_LOCATION=global` (and run `gcloud auth application-default login`).
  - **Or Google AI Studio:** comment out the `GOOGLE_*` lines in `.env` and set `GEMINI_API_KEY=<your-key>`.

### 2. Install Dependencies
```bash
cd /Users/rakeshtkpally/.gemini/antigravity/scratch/rallyform-coach
uv sync --all-extras
```

### 3. Run the Local Backend & Interface
```bash
uv run uvicorn app.fast_api_app:app --host 127.0.0.1 --port 8000 --reload
```
Then open:
- **RallyForm Local Interface:** http://127.0.0.1:8000/coach (Practice Plan, Log Results, Progress, and Execution Traces)
- **FastAPI Interactive Docs:** http://127.0.0.1:8000/docs
- **ADK Web Dev UI:** http://127.0.0.1:8000/dev-ui (or run `agents-cli playground`)
- **A2A Agent Card:** http://127.0.0.1:8000/a2a/app/.well-known/agent-card.json

---

## Reproducing the Demo Scenarios

1. **Empty History → Baseline Session:**
   - Start with a clean database (delete `data/rallyform.db` if present) and open `/coach`.
   - In **Practice Plan**, send:
     `I have 25 minutes with a partner, intermediate level, and I want to improve my doubles backhand short serve.`
   - The coach calls `get_recent_results` (empty → baseline), `find_drills`, and `propose_and_validate_plan`, returning a validated 25-minute partner plan.

2. **Mid-Conversation Replanning (25m Partner → 15m Solo):**
   - In the same session, send:
     `My partner canceled and I only have 15 minutes now.`
   - Notice the original doubles short-serve goal and level stay preserved, partner drills are excluded, the total duration (warm-up + solo drill + rest) validates `<= 15 min`, and the coach opens with a one-sentence explanation of the change.

3. **Unavailable Equipment Exclusion:**
   - Start a **New Session** and send:
     `Plan a 15-minute solo badminton footwork session for an intermediate player. I only have my racket — no floor markers and no shuttles.`
   - `fw_solo_six_corner_shadow` (requires `footwork_markers`) and `fw_solo_shuttle_transfer` (requires `shuttlecocks`) are deterministically excluded.

4. **Invalid Score Rejection & Idempotent Confirmed Save:**
   - Switch to **Log Results**, enter `21 of 20 serves landed in the target`, and click **Parse & Preview** → rejected immediately (`Successes (21) cannot exceed attempts (20)`).
   - Enter `7 of 20 serves landed in the target. Most misses went long.` (drill: `srv_solo_two_zone_t_wide` or auto-detected `srv_solo_single_zone_t`), click **Parse & Preview**, then click **Confirm & Save Result** **twice**.
   - First click writes 1 record to SQLite; second click reports `deduplicated=True` with the exact same `record_id`.

5. **App Restart → History-Driven Personalization:**
   - Stop `uvicorn` (`Ctrl+C`) and restart it (`uv run uvicorn app.fast_api_app:app --host 127.0.0.1 --port 8000`).
   - Open **Progress** → filter by **Short Serve** → the `7/20` record persists across restarts with coaching signal `simplify`.
   - In **Practice Plan** (fresh session), ask: `Plan my next 20-minute solo doubles backhand short serve session.`
   - The coach calls `get_recent_results`, cites your saved `7/20` result and long misses, keeps the serve-placement goal, and simplifies to a single T-zone target setup.

---

## Verification Commands

```bash
# 1. Deterministic unit tests (no LLM credentials required)
uv run pytest tests/unit -v

# 2. Linting & spelling checks
uv run ruff check .
uv run codespell

# 3. Live ADK 2.0 integration tests (requires ADC or GEMINI_API_KEY in .env)
uv run pytest tests/integration/test_agent.py -v

# 4. End-to-end ADK evaluation suite (requires ADC or GEMINI_API_KEY in .env)
agents-cli eval run
```
