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

"""Live ADK integration tests for RallyForm Practice Coach."""

from __future__ import annotations

from pathlib import Path

import pytest
from dotenv import load_dotenv
from google.adk.agents.run_config import RunConfig, StreamingMode
from google.adk.memory import InMemoryMemoryService
from google.adk.runners import InMemoryRunner, Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

load_dotenv()

from app.agent import app as adk_app  # noqa: E402
from app.agent import root_agent  # noqa: E402
from app.storage import PracticeStore  # noqa: E402
from app.validation import parse_result_entry  # noqa: E402


def _user_msg(text: str) -> types.Content:
    return types.Content(role="user", parts=[types.Part.from_text(text=text)])


def test_agent_stream(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify the ADK 2.0 Workflow streams a valid baseline badminton practice plan."""
    monkeypatch.setenv("RALLYFORM_DB_PATH", str(tmp_path / "stream.db"))

    session_service = InMemorySessionService()
    memory_service = InMemoryMemoryService()
    session = session_service.create_session_sync(user_id="test_user", app_name="test")
    runner = Runner(
        agent=root_agent,
        session_service=session_service,
        memory_service=memory_service,
        app_name="test",
    )

    message = _user_msg(
        "I have 25 minutes, I'm practicing alone, and I want to improve my "
        "backhand short serve for doubles."
    )

    events = list(
        runner.run(
            new_message=message,
            user_id="test_user",
            session_id=session.id,
            run_config=RunConfig(streaming_mode=StreamingMode.SSE),
        )
    )
    assert len(events) > 0, "Expected at least one event"

    has_text = any(
        ev.content and ev.content.parts and any(p.text for p in ev.content.parts)
        for ev in events
    )
    assert has_text, "Expected at least one event with text content"


@pytest.mark.asyncio
async def test_live_replan_25m_partner_to_15m_solo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live Scenario 1: 25m partner session adapts to a valid 15m solo session."""
    monkeypatch.setenv("RALLYFORM_DB_PATH", str(tmp_path / "replan.db"))
    runner = InMemoryRunner(app=adk_app)
    session = await runner.session_service.create_session(
        app_name=adk_app.name, user_id="player_replan"
    )

    turn1_events = [
        e
        async for e in runner.run_async(
            user_id="player_replan",
            session_id=session.id,
            new_message=_user_msg(
                "I have 25 minutes with a partner, intermediate level, and I want "
                "to improve my doubles backhand short serve."
            ),
        )
    ]
    assert turn1_events

    s1 = await runner.session_service.get_session(
        app_name=adk_app.name, user_id="player_replan", session_id=session.id
    )
    assert s1 is not None
    plan1 = s1.state.get("active_plan")
    assert plan1 is not None
    assert plan1["validated"] is True
    assert plan1["mode"] == "partner"
    assert plan1["total_minutes"] <= 25

    turn2_events = [
        e
        async for e in runner.run_async(
            user_id="player_replan",
            session_id=session.id,
            new_message=_user_msg(
                "My partner canceled and I only have 15 minutes now."
            ),
        )
    ]
    assert turn2_events

    s2 = await runner.session_service.get_session(
        app_name=adk_app.name, user_id="player_replan", session_id=session.id
    )
    assert s2 is not None
    plan2 = s2.state.get("active_plan")
    assert plan2 is not None
    assert plan2["validated"] is True
    assert plan2["mode"] == "solo"
    assert plan2["skill_area"] == "short_serve"
    assert plan2["total_minutes"] <= 15


@pytest.mark.asyncio
async def test_live_restart_personalization_after_7_of_20(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live Scenario 4: Fresh runner after restart recalls saved 7/20 result and adapts."""
    db_path = tmp_path / "restart.db"
    monkeypatch.setenv("RALLYFORM_DB_PATH", str(db_path))

    # Persist 7/20 long misses before "restart"
    store = PracticeStore(db_path)
    draft = parse_result_entry(
        raw_text="7 of 20 serves landed in the target. Most misses went long.",
        drill_id="srv_solo_two_zone_t_wide",
        player_id="default_player",
        practiced_at="2026-12-01T18:00:00+00:00",
    )
    store.save_confirmed_result(draft)

    # Fresh runner & fresh session (simulating complete app restart)
    fresh_runner = InMemoryRunner(app=adk_app)
    session = await fresh_runner.session_service.create_session(
        app_name=adk_app.name,
        user_id="default_player",
        state={"player_id": "default_player"},
    )
    events = [
        e
        async for e in fresh_runner.run_async(
            user_id="default_player",
            session_id=session.id,
            new_message=_user_msg(
                "Plan my next 20-minute solo doubles backhand short serve session."
            ),
        )
    ]
    full_text = " ".join(
        p.text
        for e in events
        if e.content and e.content.parts
        for p in e.content.parts
        if getattr(p, "text", None)
    ).lower()

    updated = await fresh_runner.session_service.get_session(
        app_name=adk_app.name, user_id="default_player", session_id=session.id
    )
    assert updated is not None
    plan = updated.state.get("active_plan")
    assert plan is not None
    assert plan["validated"] is True
    assert plan["total_minutes"] <= 20
    assert "7/20" in full_text or "7 of 20" in full_text
