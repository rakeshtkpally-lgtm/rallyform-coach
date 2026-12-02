# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""RallyForm Practice Coach REST API and minimal local web interface.

Mounts onto the scaffolded ADK FastAPI app (``app/fast_api_app.py``) so one
backend process serves:
- ADK Dev UI & native streaming routes (``/dev-ui``, ``/run_sse``)
- A2A JSON-RPC routes (``/a2a/app``)
- RallyForm Practice Coach API (``/api/coach/*``, ``/api/drills``, ``/api/results/*``,
  ``/api/progress``, ``/api/traces``)
- Lightweight single-file local UI at ``/coach``
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from google.adk.runners import Runner
from google.genai import types
from pydantic import BaseModel, Field

from app.app_utils import services
from app.catalog import filter_drills, normalize_equipment_list, normalize_skill_area
from app.memory import DEFAULT_PLAYER_ID
from app.observability import TRACE_RECORDER
from app.schemas import PracticeResultDraft
from app.storage import get_store
from app.validation import parse_result_entry

STATIC_UI_PATH = Path(__file__).resolve().parent / "static" / "coach.html"

router = APIRouter(tags=["rallyform"])


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, description="Natural-language message to the coach.")
    session_id: str | None = Field(
        default=None,
        description="Existing session ID to preserve constraints across follow-ups.",
    )
    player_id: str = Field(
        default=DEFAULT_PLAYER_ID,
        description="Player ID used for SQLite practice history lookup.",
    )


class ParseResultRequest(BaseModel):
    raw_text: str = Field(default="", description="Natural-language score entry.")
    drill_id: str | None = Field(default=None, description="Optional explicit drill ID.")
    successes: int | None = Field(default=None)
    attempts: int | None = Field(default=None)
    miss_pattern: str | None = Field(default=None)
    notes: str | None = Field(default=None)
    player_id: str = Field(default=DEFAULT_PLAYER_ID)
    session_id: str = Field(default="default_session")
    plan_id: str | None = Field(default=None)
    practiced_at: str | None = Field(default=None)


class ConfirmResultRequest(BaseModel):
    draft: PracticeResultDraft


def _get_or_build_runner(request: Request) -> tuple[Runner, str]:
    """Use the FastAPI lifespan Runner, or lazily build one in TestClient runs."""
    runner = getattr(request.app.state, "runner", None)
    app_name = getattr(request.app.state, "agent_app_name", "app")
    if runner is not None:
        return runner, app_name

    from app.agent import app as adk_app

    runner = Runner(
        app=adk_app,
        session_service=services.get_session_service(),
        artifact_service=services.get_artifact_service(),
        memory_service=services.get_memory_service(),
        auto_create_session=True,
    )
    request.app.state.runner = runner
    request.app.state.agent_app_name = adk_app.name
    return runner, adk_app.name


@router.get("/healthz")
async def healthz() -> dict[str, Any]:
    """Liveness and readiness probe for container and Agent Runtime deployments."""
    from app.catalog import load_catalog

    store = get_store()
    return {
        "status": "ok",
        "service": "rallyform-coach",
        "drills_loaded": len(load_catalog()),
        "storage_backend": store.storage_backend,
    }


@router.get("/coach", response_class=HTMLResponse)
async def serve_local_coach_ui() -> HTMLResponse:
    """Serve the minimal single-file local interface (Plan, Log Results, Progress)."""
    html = STATIC_UI_PATH.read_text(encoding="utf-8")
    return HTMLResponse(content=html)


@router.get("/api/drills")
async def list_drills(
    skill_area: str = Query(default=""),
    level: str = Query(default=""),
    mode: str = Query(default=""),
    available_minutes: int | None = Query(default=None),
    available_equipment: str = Query(default=""),
    unavailable_equipment: str = Query(default=""),
) -> dict[str, Any]:
    """List curated drills with optional deterministic eligibility filtering."""
    norm_area = normalize_skill_area(skill_area)
    lv = level.strip().lower()
    norm_level = lv if lv in ("beginner", "intermediate", "advanced") else None
    m = mode.strip().lower()
    norm_mode = m if m in ("solo", "partner") else None
    avail_eq = (
        normalize_equipment_list(available_equipment.split(","))
        if available_equipment.strip()
        else None
    )
    unavail_eq = (
        normalize_equipment_list(unavailable_equipment.split(","))
        if unavailable_equipment.strip()
        else None
    )
    filtered = filter_drills(
        skill_area=norm_area,
        level=norm_level,  # type: ignore[arg-type]
        mode=norm_mode,  # type: ignore[arg-type]
        available_minutes=available_minutes,
        available_equipment=avail_eq,
        unavailable_equipment=unavail_eq,
    )
    return {
        "eligible_count": len(filtered["eligible"]),
        "eligible_drills": [d.model_dump() for d in filtered["eligible"]],
        "excluded_drills": filtered["excluded"],
    }


@router.post("/api/coach/chat")
async def coach_chat(payload: ChatRequest, request: Request) -> dict[str, Any]:
    """Run one conversational turn through the ADK 2.0 RallyForm Workflow."""
    runner, app_name = _get_or_build_runner(request)
    session_id = payload.session_id or f"sess-{uuid.uuid4().hex[:10]}"
    player_id = payload.player_id or DEFAULT_PLAYER_ID

    existing = await runner.session_service.get_session(
        app_name=app_name, user_id=player_id, session_id=session_id
    )
    if existing is None:
        await runner.session_service.create_session(
            app_name=app_name,
            user_id=player_id,
            session_id=session_id,
            state={"player_id": player_id},
        )

    user_msg = types.Content(
        role="user", parts=[types.Part.from_text(text=payload.message)]
    )

    reply_chunks: list[str] = []
    workflow_output: dict[str, Any] = {}
    tool_calls: list[str] = []

    try:
        async for event in runner.run_async(
            user_id=player_id,
            session_id=session_id,
            new_message=user_msg,
        ):
            if event.content and event.content.parts:
                # Skip internal structured JSON output emitted by the intake router.
                if getattr(event, "author", None) != "intent_router_agent":
                    for part in event.content.parts:
                        if getattr(part, "text", None):
                            reply_chunks.append(part.text)
                for part in event.content.parts:
                    fc = getattr(part, "function_call", None)
                    if fc and fc.name:
                        tool_calls.append(fc.name)
            if isinstance(getattr(event, "output", None), dict):
                workflow_output = event.output
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                "Live LLM invocation failed (check GOOGLE_CLOUD_PROJECT / ADC or "
                f"GEMINI_API_KEY in .env): {exc}"
            ),
        ) from exc

    updated_session = await runner.session_service.get_session(
        app_name=app_name, user_id=player_id, session_id=session_id
    )
    state = dict(updated_session.state) if updated_session else {}

    reply_text = "\n\n".join(c.strip() for c in reply_chunks if c.strip())
    if not reply_text and isinstance(workflow_output.get("reply"), str):
        reply_text = workflow_output["reply"]

    return {
        "session_id": session_id,
        "player_id": player_id,
        "reply": reply_text,
        "plan": state.get("active_plan") or workflow_output.get("plan"),
        "constraints": state.get("session_constraints") or {},
        "pending_result_draft": state.get("pending_result_draft"),
        "last_validation_report": state.get("last_validation_report"),
        "routing": state.get("model_route_decision") or workflow_output.get("routing"),
        "tool_calls": tool_calls,
        "traces": TRACE_RECORDER.recent(limit=25, session_id=session_id),
    }


@router.get("/api/coach/session/{session_id}")
async def get_coach_session(
    session_id: str,
    request: Request,
    player_id: str = Query(default=DEFAULT_PLAYER_ID),
) -> dict[str, Any]:
    """Inspect current session constraints, active validated plan, and pending draft."""
    runner, app_name = _get_or_build_runner(request)
    session = await runner.session_service.get_session(
        app_name=app_name, user_id=player_id, session_id=session_id
    )
    if session is None:
        return {
            "session_id": session_id,
            "player_id": player_id,
            "exists": False,
            "constraints": {},
            "plan": None,
            "pending_result_draft": None,
        }
    return {
        "session_id": session_id,
        "player_id": player_id,
        "exists": True,
        "constraints": session.state.get("session_constraints") or {},
        "plan": session.state.get("active_plan"),
        "pending_result_draft": session.state.get("pending_result_draft"),
        "last_validation_report": session.state.get("last_validation_report"),
    }


@router.post("/api/results/parse")
async def parse_practice_result(payload: ParseResultRequest) -> dict[str, Any]:
    """Parse & validate natural-language or form entry without writing to SQLite."""
    draft = parse_result_entry(
        raw_text=payload.raw_text,
        drill_id=payload.drill_id,
        successes=payload.successes,
        attempts=payload.attempts,
        miss_pattern=payload.miss_pattern,
        notes=payload.notes,
        player_id=payload.player_id,
        session_id=payload.session_id,
        plan_id=payload.plan_id,
        practiced_at=payload.practiced_at,
    )
    return {
        "status": "ready_to_confirm" if draft.is_valid else "invalid",
        "draft": draft.model_dump(),
    }


@router.post("/api/results/confirm")
async def confirm_practice_result_endpoint(
    payload: ConfirmResultRequest,
) -> dict[str, Any]:
    """Validate and idempotently persist a confirmed drill result in SQLite.

    - Rejects invalid scores (e.g., 21/20) with HTTP 422.
    - Retrying the same confirmed draft returns the existing single record with
      ``deduplicated=True``.
    """
    store = get_store()
    try:
        record = store.save_confirmed_result(payload.draft)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    TRACE_RECORDER.record(
        "api_result_confirmed",
        session_id=record.session_id,
        record_id=record.record_id,
        drill_id=record.drill_id,
        score_value=record.score_value,
        deduplicated=record.deduplicated,
    )
    return {
        "status": "saved",
        "deduplicated": record.deduplicated,
        "record": record.model_dump(),
    }


@router.get("/api/progress")
async def get_progress(
    player_id: str = Query(default=DEFAULT_PLAYER_ID),
    skill_area: str = Query(default=""),
    drill_id: str = Query(default=""),
    limit: int = Query(default=20, ge=1, le=100),
) -> dict[str, Any]:
    """Return recent sessions and strictly comparable drill progress from SQLite."""
    norm_area = normalize_skill_area(skill_area)
    summary = get_store().get_progress_summary(
        player_id=player_id,
        skill_area=norm_area,
        drill_id=drill_id.strip() or None,
        limit=limit,
    )
    return summary.model_dump()


@router.get("/api/traces")
async def get_recent_traces(
    session_id: str = Query(default=""),
    limit: int = Query(default=40, ge=1, le=200),
) -> dict[str, Any]:
    """Expose recent observability plugin and validation traces for local debugging."""
    events = TRACE_RECORDER.recent(limit=limit, session_id=session_id.strip() or None)
    return {"count": len(events), "events": events}
