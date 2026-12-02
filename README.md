# RallyForm Practice Coach

**RallyForm Practice Coach** is a runnable badminton practice coaching MVP for recreational players built with **Google ADK 2.0 (`Workflow` graph API)** and `agents-cli`.

It uses **one LLM agent** (`coach_agent`) for natural-language planning, focused follow-ups, drill selection, and conversational replanning, while **deterministic Python code** strictly enforces drill eligibility, total time limits (including warm-up and rest), score validation, idempotent confirmation writes, and comparable-only progress history in SQLite.

---

## Project Layout (Easy to Locate)

```text
rallyform-coach/
├── app/
│   ├── agent.py                  # ADK 2.0 Workflow graph (load_session_context -> coach_agent -> verify_and_emit_plan) + App
│   ├── tools.py                  # Typed ADK tools: find_drills, get_recent_results, propose_and_validate_plan, draft/confirm result
│   ├── data/drills.json          # Curated 12-drill JSON catalog (short-serve & footwork, solo & partner)
│   ├── catalog.py                # Catalog loader, equipment synonym normalization, deterministic eligibility filter
│   ├── validation.py             # Deterministic Python validation (time budget, partner/equipment rules, score bounds, idempotency keys)
│   ├── storage.py                # Persistent SQLite repository (plans, confirmed results with UNIQUE idempotency_key, comparable progress)
│   ├── memory.py                 # Session constraint merging, EventsCompactionConfig, PreloadMemoryTool + after_agent_callback
│   ├── observability.py          # OpenTelemetry spans + CoachObservabilityPlugin (BasePlugin) + local trace ring buffer
│   ├── schemas.py                # Shared Pydantic v2 models
│   ├── api.py                    # RallyForm REST endpoints (/api/coach/chat, /api/drills, /api/results/*, /api/progress, /api/traces, /coach)
│   ├── static/coach.html         # Minimal local 3-tab UI (Practice Plan, Log Results, Progress) served by FastAPI
│   ├── fast_api_app.py           # Unified FastAPI server (ADK /dev-ui + /run_sse + A2A + Reasoning Engine + RallyForm routes)
│   └── app_utils/                # Shared session/artifact/memory services, A2A routes, Reasoning Engine adapter
├── tests/
│   ├── unit/                     # Deterministic credential-less tests (all 5 core scenarios + API + Workflow post-guard)
│   ├── integration/              # Live ADK 2.0 multi-turn replanning, restart personalization, and E2E server tests
│   └── eval/                     # `agents-cli eval run` dataset, LLM-as-judge metric, and deterministic tool/guardrail metric
├── .github/workflows/            # GitHub Actions CI/CD (pr_checks.yaml, staging.yaml, deploy-to-prod.yaml)
├── deployment/terraform/         # Agent Runtime Terraform + Cloud Trace / Prompt-Response Logging (telemetry.tf)
└── Dockerfile                    # Production container image
```

---

## How a User Message Flows Through the System (Learning Walkthrough)

Understanding the exact path from a player's message to a validated plan and persisted result:

```text
User Message ("I have 25 minutes with a partner, doubles backhand short serve")
   │
   ▼
1. Entry Surface (`app/api.py` POST /api/coach/chat  OR  ADK /run_sse  OR  A2A /a2a/app)
   • Loads/creates the ADK session in shared `SessionService` (preserves session_id across follow-ups).
   • `CoachObservabilityPlugin` (`app/observability.py`) records `user_message` and `run_start`.
   │
   ▼
2. ADK 2.0 Pre-Node — `load_session_context` (`app/agent.py`)
   • Normalizes raw user input and reads `session_constraints`, `active_plan`, and `pending_result_draft` from `ctx.state`.
   • Queries SQLite (`app/storage.py`) for compact persisted history summaries (`short_serve` and `footwork`) so cross-restart history is always visible.
   • Writes `{session_context_summary}` into session state via `Event(output=user_text, state=...)`.
   │
   ▼
3. Single LLM Agent — `coach_agent` (`app/agent.py`, `LlmAgent`, `mode="single_turn"`, `include_contents="default"`)
   • `PreloadMemoryTool()` automatically injects relevant cross-session memories when MemoryService has entries.
   • Reads conversation history + `{session_context_summary}`.
   • Selects ADK FunctionTools in `app/tools.py`:
       (a) `get_recent_results(...)` -> reads SQLite (`PracticeStore.get_progress_summary`):
             • Empty history -> `coaching_signal = "baseline"`
             • 7/20 with long misses -> `coaching_signal = "simplify"`, recommends single T-zone target (`srv_solo_single_zone_t`)
       (b) `find_drills(...)` -> calls `filter_drills` (`app/catalog.py`) against `app/data/drills.json`:
             • Deterministically filters by skill, level, solo/partner mode, minimum duration, and equipment availability.
             • Returns both `eligible_drills` and `excluded_drills` with exact reasons.
       (c) `propose_and_validate_plan(...)` -> merges updated constraints onto `tool_context.state["session_constraints"]`
           (preserving untouched constraints from earlier turns!) and runs `validate_plan(...)` (`app/validation.py`).
   │
   ▼
4. Deterministic Plan Validation (`app/validation.py` + ADK 2.0 Post-Node `verify_and_emit_plan`)
   • `validate_plan()` enforces hard rules in Python:
       - `available_minutes >= 5` and at least one catalog drill block
       - Every `drill_id` exists in `drills.json` (no hallucinated drills)
       - Solo mode forbids `partner_required` drills
       - Drills requiring unavailable equipment are rejected
       - `sum(warm-up + drill + rest + cooldown minutes) <= available_minutes`
       - Each drill's duration falls within `[min_minutes, max_minutes]` with instructions and a measurable target
   • Validated plans are persisted to SQLite (`practice_plans` table) and stored in `ctx.state["active_plan"]`.
   • After `coach_agent` finishes, `verify_and_emit_plan` (`app/agent.py`) runs a second deterministic validation pass
     as a defense-in-depth guard before emitting the final workflow `Event(output=...)`.
   • `after_agent_callback=generate_memories_callback` writes turn memories to ADK `MemoryService` when configured.
   │
   ▼
5. Logging & Confirming Results (`app/validation.py` + `app/storage.py`)
   • Player submits natural language ("7 of 20 serves landed in the target. Most misses went long.") or form values via
     `POST /api/results/parse` (or `draft_practice_result` in chat).
   • Python parses counts & miss pattern, validates bounds (rejecting e.g. `21/20`), and computes a deterministic SHA-256
     `idempotency_key` — **without writing to SQLite yet**.
   • Only after explicit confirmation (`POST /api/results/confirm` or `confirm_practice_result(confirm=True)`) does
     `PracticeStore.save_confirmed_result()` re-validate and insert into SQLite `practice_results` under a
     `UNIQUE(idempotency_key)` constraint. Retrying the same confirmation returns the single existing row with
     `deduplicated=True`.
   • Progress queries (`GET /api/progress` and `get_recent_results`) group comparable series strictly by
     `(drill_id, scoring_setup_key)` so different drills or target setups are never compared apples-to-oranges.
```

---

## Configuration of the Five Core Pillars

| Pillar | Where It Lives | What Is Configured |
|---|---|---|
| **Context & Memory** | `app/memory.py`, `app/storage.py`, `app/app_utils/services.py`, `app/agent.py` | Within-session `ctx.state` constraint merging for replanning; token-based `EventsCompactionConfig` (`token_threshold=24000`, `event_retention_size=6`); `PreloadMemoryTool()` + `after_agent_callback=generate_memories_callback` wired to shared `MemoryService` (`VertexAiMemoryBankService` on Agent Runtime, `InMemoryMemoryService` locally); durable SQLite persistence across restarts (`RALLYFORM_DB_PATH`). |
| **Tool & Interface Design** | `app/data/drills.json`, `app/tools.py`, `app/api.py`, `app/static/coach.html` | 12 curated short-serve & footwork drills (solo & partner); 5 strictly-typed ADK tools (no default values, JSON-serializable dicts); backend-served REST API + minimal zero-dependency local UI at `/coach` with Practice Plan, Log Results, and Progress tabs, plus ADK `/dev-ui` and A2A `/a2a/app`. |
| **Orchestration & Logic** | `app/agent.py`, `app/catalog.py`, `app/validation.py` | ADK 2.0 `Workflow` (`START -> load_session_context -> coach_agent -> verify_and_emit_plan`) with **one `LlmAgent`** (`coach_agent`) and deterministic Python guards enforcing eligibility, time budgets (warm-up + drills + rest), score bounds, and idempotent DB writes. |
| **Observability & Tracing** | `app/observability.py`, `app/fast_api_app.py`, `deployment/terraform/*/telemetry.tf` | OpenTelemetry tracer + `CoachObservabilityPlugin(BasePlugin)` attached to `App(plugins=[...])` capturing structured JSON logs and latencies for runs, agents, model calls, tools, and plan validations (inspectable locally at `GET /api/traces`); Cloud Trace (`otel_to_cloud`) and Prompt-Response Logging (GCS + BigQuery sinks) in Terraform. |
| **Infrastructure & CI/CD** | `Dockerfile`, `deployment/terraform/`, `.github/workflows/` | Production Agent Runtime `Dockerfile`, single-project & CI/CD Terraform (`iam.tf`, `service.tf`, `telemetry.tf`, `wif.tf`, `github.tf`), and GitHub Actions (`pr_checks.yaml` for lint + unit + integration tests, `staging.yaml` for deploy + Locust load tests, `deploy-to-prod.yaml`). |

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
