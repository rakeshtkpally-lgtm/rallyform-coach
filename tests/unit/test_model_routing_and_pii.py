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

"""Deterministic unit tests for strategic model routing and active PII scrubbing."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from app.model_router import (
    FAST_MODEL,
    REASONING_MODEL,
    STANDARD_MODEL,
    IntentRoute,
    ModelRoutingPolicy,
    apply_strategic_model_routing,
)
from app.observability import TRACE_RECORDER, CoachObservabilityPlugin, TraceRecorder
from app.pii import scrub_content, scrub_payload, scrub_text
from app.storage import PracticeStore
from app.validation import parse_result_entry


def test_strategic_model_routing_tiers_and_guardrails() -> None:
    """Verify fast, standard, and reasoning tier routing across specialist agents."""
    policy = ModelRoutingPolicy(
        fast_model=FAST_MODEL,
        standard_model=STANDARD_MODEL,
        reasoning_model=REASONING_MODEL,
    )

    # 1. Progress query -> progress_analyst_agent on FAST tier
    d_prog = policy.resolve(
        route=IntentRoute(
            intent="progress_query",
            complexity="simple",
            reason="Checking comparable trend",
        ),
        user_text="Show my short serve progress.",
        has_active_plan=False,
        has_pending_draft=False,
        has_prior_history=True,
    )
    assert d_prog.target_agent == "progress_analyst_agent"
    assert d_prog.model_tier == "fast"
    assert d_prog.model_name == FAST_MODEL

    # 2. Simple baseline planning -> session_planner_agent on STANDARD tier
    d_base = policy.resolve(
        route=IntentRoute(
            intent="plan_session",
            complexity="simple",
            reason="Baseline solo plan",
        ),
        user_text="I have 20 minutes solo to practice short serves.",
        has_active_plan=False,
        has_pending_draft=False,
        has_prior_history=False,
    )
    assert d_base.target_agent == "session_planner_agent"
    assert d_base.model_tier == "standard"
    assert d_base.model_name == STANDARD_MODEL

    # 3. Mid-session replanning -> escalates session_planner_agent to REASONING tier
    d_replan = policy.resolve(
        route=IntentRoute(
            intent="plan_session",
            complexity="simple",
            reason="Updating time and partner mode",
        ),
        user_text="My partner canceled and I only have 15 minutes now.",
        has_active_plan=True,
        has_pending_draft=False,
        has_prior_history=False,
    )
    assert d_replan.target_agent == "session_planner_agent"
    assert d_replan.model_tier == "reasoning"
    assert d_replan.model_name == REASONING_MODEL

    # 4. Active pending draft + confirmation -> deterministically routes to result_logger_agent
    d_confirm = policy.resolve(
        route=IntentRoute(
            intent="progress_query",
            complexity="simple",
            reason="Ambiguous short reply",
        ),
        user_text="Yes, confirm and save it.",
        has_active_plan=False,
        has_pending_draft=True,
        has_prior_history=False,
    )
    assert d_confirm.intent == "log_result"
    assert d_confirm.target_agent == "result_logger_agent"
    assert d_confirm.model_tier == "standard"


@pytest.mark.asyncio
async def test_before_model_callback_applies_routed_model() -> None:
    """apply_strategic_model_routing overrides llm_request.model and logs telemetry."""
    TRACE_RECORDER.clear()
    fake_ctx = SimpleNamespace(
        session=SimpleNamespace(id="sess-route"),
        invocation_id="inv-1",
        state={
            "model_route_decision": {
                "target_agent": "session_planner_agent",
                "model_tier": "reasoning",
                "model_name": REASONING_MODEL,
                "reason": "mid-conversation replanning",
            }
        },
    )
    req = LlmRequest(model=STANDARD_MODEL)
    result = await apply_strategic_model_routing(fake_ctx, req)  # type: ignore[arg-type]

    assert result is None
    assert req.model == REASONING_MODEL
    events = TRACE_RECORDER.recent(limit=5, session_id="sess-route")
    assert any(
        e["event_type"] == "model_routed" and e["model"] == REASONING_MODEL
        for e in events
    )


def test_pii_scrub_text_and_payload_preserves_badminton_scores() -> None:
    """Scrubs emails, phones, SSNs, Luhn cards, IPs, and secrets without touching scores."""
    raw = (
        "Email alex.player@example.com or call 555-234-5678 (SSN 123-45-6789, "
        "IP 192.168.1.42, key AIzaSyD-1234567890abcdefghijk, password=supersecret). "
        "Result: 7 of 20 serves landed in 15 minutes."
    )
    cleaned, report = scrub_text(raw)

    assert "alex.player@example.com" not in cleaned
    assert "555-234-5678" not in cleaned
    assert "123-45-6789" not in cleaned
    assert "192.168.1.42" not in cleaned
    assert "AIzaSyD" not in cleaned
    assert "supersecret" not in cleaned
    assert "[REDACTED_EMAIL]" in cleaned
    assert "[REDACTED_PHONE]" in cleaned
    assert "[REDACTED_SSN]" in cleaned
    assert "[REDACTED_IP]" in cleaned
    assert "[REDACTED_SECRET]" in cleaned
    # Badminton scores and durations remain intact!
    assert "7 of 20 serves landed in 15 minutes." in cleaned
    assert report.redacted_count >= 6
    assert {"email", "phone", "ssn", "ip_address", "secret"} <= report.categories

    nested, nested_report = scrub_payload(
        {"email": "user@domain.com", "notes": "Hit 12/20 serves", "api_key": "tok12345"}
    )
    assert nested["email"] == "[REDACTED_FIELD]"
    assert nested["api_key"] == "[REDACTED_FIELD]"
    assert nested["notes"] == "Hit 12/20 serves"
    assert nested_report.redacted_count == 2


@pytest.mark.asyncio
async def test_observability_plugin_actively_scrubs_user_input_and_model_output() -> None:
    """CoachObservabilityPlugin scrubs PII from incoming Content, outgoing LlmResponse, and traces."""
    recorder = TraceRecorder()
    plugin = CoachObservabilityPlugin(recorder=recorder)

    inv_ctx = SimpleNamespace(
        session=SimpleNamespace(id="sess-pii"),
        invocation_id="inv-pii",
        app_name="app",
    )
    user_msg = types.Content(
        role="user",
        parts=[
            types.Part.from_text(
                text="My email is coach.test@example.com and I have 15 minutes solo."
            )
        ],
    )
    sanitized_user = await plugin.on_user_message_callback(
        invocation_context=inv_ctx,  # type: ignore[arg-type]
        user_message=user_msg,
    )
    assert sanitized_user is not None
    assert "coach.test@example.com" not in sanitized_user.parts[0].text
    assert "[REDACTED_EMAIL]" in sanitized_user.parts[0].text
    assert "15 minutes solo" in sanitized_user.parts[0].text

    # Trace recorder must also contain zero raw PII
    recorded = recorder.recent(limit=5, session_id="sess-pii")
    assert recorded and recorded[-1]["pii_redacted"] is True
    assert "coach.test@example.com" not in str(recorded)

    # Model output scrubbing
    cb_ctx = SimpleNamespace(
        session=SimpleNamespace(id="sess-pii"),
        invocation_id="inv-pii",
        agent_name="session_planner_agent",
    )
    leaky_resp = LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text="Contact 555-867-5309 for court booking.")],
        )
    )
    sanitized_resp = await plugin.after_model_callback(
        callback_context=cb_ctx,  # type: ignore[arg-type]
        llm_response=leaky_resp,
    )
    assert sanitized_resp is not None
    assert "555-867-5309" not in sanitized_resp.content.parts[0].text
    assert "[REDACTED_PHONE]" in sanitized_resp.content.parts[0].text


def test_sqlite_result_persistence_scrubs_pii_from_notes(tmp_path: Path) -> None:
    """PII typed into practice result notes is scrubbed before saving to SQLite."""
    store = PracticeStore(tmp_path / "pii.db")
    draft = parse_result_entry(
        raw_text="7 of 20 serves landed in the target. Most misses went long. Call 555-234-5678.",
        drill_id="srv_solo_single_zone_t",
        practiced_at="2026-12-01T18:00:00+00:00",
    )
    assert draft.is_valid
    assert draft.successes == 7 and draft.attempts == 20
    assert draft.miss_pattern == "long"
    assert "555-234-5678" not in draft.notes
    assert "[REDACTED_PHONE]" in draft.notes

    saved = store.save_confirmed_result(draft)
    reloaded = store.list_results()[0]
    assert saved.record_id == reloaded.record_id
    assert "555-234-5678" not in reloaded.notes
    assert "555-234-5678" not in reloaded.raw_input

    content, rep = scrub_content(
        types.Content(role="user", parts=[types.Part.from_text(text="Safe text")])
    )
    assert content is not None and not rep.has_redactions
