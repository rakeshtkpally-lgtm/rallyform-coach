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

"""RallyForm Practice Coach built with the ADK 2.0 graph Workflow API.

Architecture (one LLM agent inside a deterministic ADK 2.0 graph):

    START
      └─> load_session_context (FunctionNode)
            Normalizes user input, initializes session constraints, and loads a
            compact persisted SQLite history briefing into state.
            └─> coach_agent (Single LlmAgent, mode="single_turn", include_contents="default")
                  Handles natural-language coaching, focused follow-ups, drill
                  selection, conversational replanning, and tool orchestration.
                  └─> verify_and_emit_plan (FunctionNode)
                        Deterministic Python post-validation guard enforcing
                        time limits, equipment, and partner eligibility before
                        emitting the structured workflow output Event.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any

from google.adk import Agent, Context, Event, Workflow
from google.adk.apps import App, ResumabilityConfig
from google.adk.models import Gemini
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from google.genai import types

from app.catalog import load_catalog
from app.memory import (
    DEFAULT_PLAYER_ID,
    build_events_compaction_config,
    build_session_context_summary,
    generate_memories_callback,
)
from app.observability import TRACE_RECORDER, CoachObservabilityPlugin
from app.schemas import PracticePlan, SessionConstraints
from app.storage import get_store
from app.tools import (
    confirm_practice_result,
    draft_practice_result,
    find_drills,
    get_recent_results,
    propose_and_validate_plan,
)
from app.validation import validate_plan

# Preserved default model from the agents-cli scaffold.
MODEL = os.getenv("MODEL_NAME", "gemini-3.8-flash")

COACH_INSTRUCTION = """You are **RallyForm Practice Coach**, a practical, encouraging badminton practice coach for recreational players.

Current Session Context & Persisted Practice History:
{session_context_summary}

Core Coaching Rules (Follow Strictly):
1. **Capture Constraints & Ask Focused Follow-Ups:**
   - Track the player's skill goal (`short_serve` or `footwork`), level (`beginner`, `intermediate`, `advanced`), available time (minutes), practice mode (`solo` or `partner`), and any equipment limits.
   - If a missing detail genuinely determines which drills are eligible (for example: missing skill goal, missing available time, or unclear solo vs. partner mode), ask ONE brief, focused follow-up question instead of guessing.
   - If only the level is omitted and enough details exist to plan, default sensibly to `intermediate` (or note your assumption briefly) rather than stalling.

2. **Always Ground Plans in Tools & History:**
   - Before building or revising a practice plan, ALWAYS call `get_recent_results` for the relevant `skill_area` so you personalize based on persisted history across restarts:
     * **Empty history (`has_history_for_skill=False`):** design a clean **baseline session** and explicitly tell the player this first session establishes their measurable baseline.
     * **Low score (`coaching_signal='simplify'`):** keep the player's skill goal, simplify the drill setup (e.g., after `7/20` short serves with misses going long, keep the serve-placement goal, use ONE target zone such as `srv_solo_single_zone_t`, and explain the adjustment directly referencing that recorded `7/20` result and long misses).
     * **Mid score (`coaching_signal='repeat'`):** repeat the same drill & scoring setup to lock in consistency.
     * **Strong score (`coaching_signal='progress'`):** progress to a harder drill or second target zone.
     * Only compare results when `drill_id` and `scoring_setup_key` match.
   - ALWAYS call `find_drills` to inspect eligible drills from the curated catalog and check what was excluded (e.g., partner-only drills or unavailable equipment). Never invent drill IDs.
   - ALWAYS call `propose_and_validate_plan` before presenting any practice plan to the player. Include warm-up and rest blocks in `blocks_json` so `total_minutes <= available_minutes`.
   - If `propose_and_validate_plan` returns `validation_failed` or `find_drills` finds zero eligible drills (too little time or missing gear), either adjust your selection and re-validate OR clearly explain what prevents a valid plan and offer a concrete feasible adjustment.

3. **Conversational Replanning (Preserve Unchanged Constraints):**
   - When the player sends a follow-up like "My partner canceled", "I only have 15 minutes now", or "I don't have cones/markers", preserve their original skill goal and every constraint they did NOT change.
   - Re-run `find_drills` and `propose_and_validate_plan` with the updated constraint(s), pass a crisp one-sentence `change_summary`, and open your response with that one-sentence explanation of the meaningful change.

4. **Logging Results Safely (Confirm Before Saving):**
   - When the player reports what happened in practice (e.g., "7 of 20 serves landed in the target. Most misses went long."), call `draft_practice_result`.
   - If `draft_practice_result` returns `invalid_result` (e.g., 21/20), explain why it is invalid and ask for corrected numbers.
   - If valid (`awaiting_confirmation`), display the parsed drill, score, and miss pattern clearly and ask the player to confirm before saving.
   - Only call `confirm_practice_result(confirm=True)` after the player explicitly confirms.

5. **Readable Output Format for Validated Plans:**
   - State the time budget (`total_minutes / available_minutes min`), mode (`solo`/`partner`), level, and personalization note (baseline or specific recorded result).
   - List every block in order (warm-up, drills, rest) with minutes, concise instructions, and the measurable target.
"""


def _extract_user_text(node_input: Any) -> str:
    """Normalize START input (types.Content, dict, or str) into plain text."""
    if isinstance(node_input, str):
        return node_input.strip()
    if isinstance(node_input, dict):
        return json.dumps(node_input)
    if isinstance(node_input, types.Content):
        parts = [p.text for p in (node_input.parts or []) if p.text]
        return "\n".join(parts).strip()
    return str(node_input).strip()


def _text_event(text: str) -> Event:
    """Create a user-facing model text Event for ADK Web / CLI / A2A UIs."""
    return Event(
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text=text)],
        )
    )


def load_session_context(node_input: Any, ctx: Context) -> Event:
    """Deterministic pre-processing node loading state & persisted SQLite history."""
    user_text = _extract_user_text(node_input)
    player_id = str(ctx.state.get("player_id") or DEFAULT_PLAYER_ID)
    constraints = dict(ctx.state.get("session_constraints") or {})
    active_plan = ctx.state.get("active_plan")
    pending_draft = ctx.state.get("pending_result_draft")

    store = get_store()
    summary = build_session_context_summary(
        player_id=player_id,
        constraints=constraints,
        active_plan=active_plan if isinstance(active_plan, dict) else None,
        pending_draft=pending_draft if isinstance(pending_draft, dict) else None,
        store=store,
    )

    state_delta = {
        "player_id": player_id,
        "session_constraints": constraints,
        "session_context_summary": summary,
    }
    return Event(output=user_text, state=state_delta)


def verify_and_emit_plan(node_input: Any, ctx: Context) -> Iterator[Event]:
    """Deterministic post-validation guard executed after the single LLM agent.

    Re-checks any ``active_plan`` stored in session state against the current
    constraints using ``app.validation.validate_plan``. Guarantees that no plan
    violating duration, equipment, or solo/partner rules ever passes silently.
    """
    raw_plan = ctx.state.get("active_plan")
    raw_constraints = ctx.state.get("session_constraints") or {}
    pending_draft = ctx.state.get("pending_result_draft")
    reply_text = _extract_user_text(node_input)

    if isinstance(raw_plan, dict) and raw_plan:
        plan = PracticePlan.model_validate(raw_plan)
        constraints = SessionConstraints.model_validate(raw_constraints)
        report = validate_plan(plan, constraints, catalog=load_catalog())

        TRACE_RECORDER.record(
            "workflow_post_verify",
            session_id=ctx.session.id,
            plan_id=plan.plan_id,
            is_valid=report.is_valid,
            computed_total_minutes=report.computed_total_minutes,
            errors=report.errors,
        )

        if not report.is_valid:
            correction = (
                "Plan validation guard blocked an invalid plan before display: "
                + "; ".join(report.errors)
            )
            if report.suggested_adjustments:
                correction += " Suggested adjustment: " + " ".join(
                    report.suggested_adjustments
                )
            yield _text_event(correction)
            yield Event(
                output={
                    "status": "plan_rejected_by_guard",
                    "errors": report.errors,
                    "suggested_adjustments": report.suggested_adjustments,
                    "constraints": constraints.model_dump(),
                    "reply": correction,
                },
                state={"active_plan": None, "last_validation_report": report.model_dump()},
            )
            return

        yield Event(
            output={
                "status": "ok",
                "reply": reply_text,
                "plan": plan.model_dump(),
                "constraints": constraints.model_dump(),
                "validation": report.model_dump(),
                "pending_result_draft": pending_draft,
            }
        )
        return

    yield Event(
        output={
            "status": "ok",
            "reply": reply_text,
            "plan": None,
            "constraints": raw_constraints,
            "pending_result_draft": pending_draft,
        }
    )


# ---------------------------------------------------------------------------
# Single LlmAgent (conversational coaching, tool selection, and replanning)
# ---------------------------------------------------------------------------

coach_agent = Agent(
    name="coach_agent",
    model=Gemini(
        model=MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    mode="single_turn",
    include_contents="default",
    description=(
        "Single badminton practice coach agent handling intake, drill selection, "
        "conversational replanning, result drafting, and history-driven personalization."
    ),
    instruction=COACH_INSTRUCTION,
    generate_content_config=types.GenerateContentConfig(
        temperature=0.2,
    ),
    tools=[
        find_drills,
        get_recent_results,
        propose_and_validate_plan,
        draft_practice_result,
        confirm_practice_result,
        PreloadMemoryTool(),
    ],
    after_agent_callback=generate_memories_callback,
)


# ---------------------------------------------------------------------------
# ADK 2.0 Graph Workflow — root_agent & App container
# ---------------------------------------------------------------------------

observability_plugin = CoachObservabilityPlugin()

root_agent = Workflow(
    # Keep in sync with create_params.root_agent_name in agents-cli-manifest.yaml.
    name="rallyform_coach",
    description=(
        "RallyForm Practice Coach: ADK 2.0 graph workflow wrapping a single "
        "badminton practice coach agent between deterministic context-loading "
        "and plan-validation guard nodes."
    ),
    edges=[
        ("START", load_session_context, coach_agent, verify_and_emit_plan),
    ],
)

app = App(
    root_agent=root_agent,
    name="app",
    plugins=[observability_plugin],
    events_compaction_config=build_events_compaction_config(MODEL),
    resumability_config=ResumabilityConfig(is_resumable=True),
)
