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

"""Deterministic tests for ADK 2.0 Workflow graph, observability plugin, memory, and FastAPI routes."""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from google.adk import Context, Event, Workflow
from google.adk.agents import LlmAgent
from google.adk.apps import App, ResumabilityConfig
from google.adk.runners import InMemoryRunner
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from google.genai import types

from app.agent import (
    FAST_MODEL,
    STANDARD_MODEL,
    dispatch_route,
    intent_router_agent,
    load_session_context,
    progress_analyst_agent,
    result_logger_agent,
    root_agent,
    session_planner_agent,
    verify_and_emit_plan,
)
from app.agent import (
    app as adk_app,
)
from app.api import router as rallyform_router
from app.memory import generate_memories_callback
from app.model_router import apply_strategic_model_routing
from app.observability import TRACE_RECORDER, CoachObservabilityPlugin
from app.schemas import PlanBlock, PracticePlan


def test_adk2_workflow_structure_multi_agent_and_five_pillars() -> None:
    """Verify ADK 2.0 multi-agent Workflow, strategic model tiers, memory, compaction, and tracing."""
    assert isinstance(root_agent, Workflow)
    assert root_agent.name == "rallyform_coach"

    nodes = list(root_agent.graph.nodes)
    node_names = {n.name for n in nodes}
    assert {
        "load_session_context",
        "intent_router_agent",
        "dispatch_route",
        "session_planner_agent",
        "result_logger_agent",
        "progress_analyst_agent",
        "verify_and_emit_plan",
    } <= node_names

    # Verify multi-agent specialist architecture (router + 3 domain specialists)
    llm_nodes = {n.name: n for n in nodes if isinstance(n, LlmAgent)}
    assert set(llm_nodes.keys()) == {
        "intent_router_agent",
        "session_planner_agent",
        "result_logger_agent",
        "progress_analyst_agent",
    }

    # Verify strategic model tier allocation & dynamic routing callback
    assert intent_router_agent.model.model == FAST_MODEL
    assert progress_analyst_agent.model.model == FAST_MODEL
    assert result_logger_agent.model.model == STANDARD_MODEL
    assert session_planner_agent.model.model == STANDARD_MODEL
    assert session_planner_agent.before_model_callback is apply_strategic_model_routing
    assert result_logger_agent.before_model_callback is apply_strategic_model_routing
    assert progress_analyst_agent.before_model_callback is apply_strategic_model_routing
    assert dispatch_route is not None

    # Context & Memory checks
    assert any(isinstance(t, PreloadMemoryTool) for t in session_planner_agent.tools)
    assert session_planner_agent.after_agent_callback is generate_memories_callback
    assert adk_app.events_compaction_config is not None
    assert adk_app.resumability_config is not None
    assert adk_app.resumability_config.is_resumable is True

    # Observability & PII plugin check
    assert adk_app.name == "app"
    assert any(isinstance(p, CoachObservabilityPlugin) for p in adk_app.plugins)


@pytest.mark.asyncio
async def test_workflow_post_guard_blocks_invalid_plan_deterministically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If an invalid plan ever lands in session state, verify_and_emit_plan rejects it."""
    monkeypatch.setenv("RALLYFORM_DB_PATH", str(tmp_path / "wf.db"))
    TRACE_RECORDER.clear()

    def rogue_coach_stub(node_input: str, ctx: Context) -> Event:
        # Simulate an LLM accidentally saving a partner drill into a solo 15m session.
        bad_plan = PracticePlan(
            plan_id="PLAN-BAD",
            session_id=ctx.session.id,
            player_id="default_player",
            created_at=datetime.datetime.now(datetime.UTC).isoformat(),
            skill_goal="Backhand short serve",
            skill_area="short_serve",
            level="intermediate",
            mode="solo",
            available_minutes=15,
            total_minutes=10,
            blocks=[
                PlanBlock(
                    block_type="drill",
                    title="Partner Doubles Backhand Short Serve Feedback Loop",
                    drill_id="srv_partner_target_feed",
                    minutes=10,
                    instructions=["Partner feeds serves."],
                    target="13/20 tight serves",
                )
            ],
            validated=False,
        )
        return Event(
            output="Here is your plan.",
            state={
                "session_constraints": {
                    "skill_goal": "Backhand short serve",
                    "skill_area": "short_serve",
                    "level": "intermediate",
                    "mode": "solo",
                    "available_minutes": 15,
                },
                "active_plan": bad_plan.model_dump(),
            },
        )

    test_wf = Workflow(
        name="rallyform_guard_test",
        edges=[("START", load_session_context, rogue_coach_stub, verify_and_emit_plan)],
    )
    plugin = CoachObservabilityPlugin(recorder=TRACE_RECORDER)
    test_app = App(
        name="test_app",
        root_agent=test_wf,
        plugins=[plugin],
        resumability_config=ResumabilityConfig(is_resumable=True),
    )
    runner = InMemoryRunner(app=test_app)
    session = await runner.session_service.create_session(
        app_name="test_app", user_id="player1"
    )
    events: list[Any] = [
        ev
        async for ev in runner.run_async(
            user_id="player1",
            session_id=session.id,
            new_message=types.Content(
                role="user", parts=[types.Part.from_text(text="Plan 15m solo serve")]
            ),
        )
    ]

    dict_outputs = [e.output for e in events if isinstance(e.output, dict)]
    assert dict_outputs
    final = dict_outputs[-1]
    assert final["status"] == "plan_rejected_by_guard"
    assert any("requires a partner" in err for err in final["errors"])

    # Verify observability plugin captured the run
    trace_types = [t["event_type"] for t in TRACE_RECORDER.recent(limit=20)]
    assert "run_start" in trace_types
    assert "workflow_post_verify" in trace_types
    assert "run_complete" in trace_types


def test_fastapi_local_ui_and_deterministic_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify /coach UI, /api/drills, /api/results/parse+confirm, /api/progress, /api/traces."""
    monkeypatch.setenv("RALLYFORM_DB_PATH", str(tmp_path / "api.db"))

    api_app = FastAPI()
    api_app.include_router(rallyform_router)
    client = TestClient(api_app)

    # 1. Local UI serves Practice Plan, Log Results, Progress
    ui = client.get("/coach")
    assert ui.status_code == 200
    assert "Practice Plan" in ui.text
    assert "Log Results" in ui.text
    assert "Progress" in ui.text

    # 2. Drills catalog filters unavailable equipment cleanly
    drills_resp = client.get(
        "/api/drills",
        params={
            "skill_area": "short_serve",
            "mode": "solo",
            "unavailable_equipment": "target_marker,string_or_tape",
        },
    )
    assert drills_resp.status_code == 200
    drills_data = drills_resp.json()
    ids = [d["id"] for d in drills_data["eligible_drills"]]
    assert ids == ["srv_solo_no_marker_line"]

    # 3. Empty progress initially returns baseline signal
    empty_prog = client.get("/api/progress", params={"skill_area": "short_serve"})
    assert empty_prog.status_code == 200
    assert empty_prog.json()["coaching_signal"] == "baseline"

    # 4. Invalid score (21/20) rejected on parse AND rejected with 422 on confirm
    bad_parse = client.post(
        "/api/results/parse",
        json={
            "raw_text": "21 of 20 serves landed in target",
            "drill_id": "srv_solo_single_zone_t",
        },
    )
    assert bad_parse.status_code == 200
    bad_draft = bad_parse.json()["draft"]
    assert bad_draft["is_valid"] is False

    bad_confirm = client.post("/api/results/confirm", json={"draft": bad_draft})
    assert bad_confirm.status_code == 422

    # 5. Valid 7/20 result parses -> confirms -> safe idempotent retry
    good_parse = client.post(
        "/api/results/parse",
        json={
            "raw_text": "7 of 20 serves landed in the target. Most misses went long.",
            "drill_id": "srv_solo_single_zone_t",
            "practiced_at": "2026-12-01T20:00:00+00:00",
        },
    )
    assert good_parse.status_code == 200
    good_draft = good_parse.json()["draft"]
    assert good_draft["is_valid"] is True
    assert good_draft["successes"] == 7
    assert good_draft["attempts"] == 20
    assert good_draft["miss_pattern"] == "long"

    c1 = client.post("/api/results/confirm", json={"draft": good_draft})
    c2 = client.post("/api/results/confirm", json={"draft": good_draft})
    assert c1.status_code == 200 and c1.json()["deduplicated"] is False
    assert c2.status_code == 200 and c2.json()["deduplicated"] is True
    assert c1.json()["record"]["record_id"] == c2.json()["record"]["record_id"]

    # 6. Progress reflects 7/20 and recommends simplification
    prog = client.get("/api/progress", params={"skill_area": "short_serve"}).json()
    assert prog["has_history_for_skill"] is True
    assert prog["coaching_signal"] == "simplify"
    assert len(prog["recent_results"]) == 1

    # 7. Traces endpoint responds with recorded events
    traces = client.get("/api/traces").json()
    assert traces["count"] >= 1
