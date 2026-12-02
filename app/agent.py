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

"""RallyForm Practice Coach — Multi-Agent ADK 2.0 Graph Workflow with Strategic Model Routing.

Architecture:

    START
      └─> load_session_context (FunctionNode)
            • Actively scrubs PII/secrets (defense in depth), initializes session
              constraints, and loads persisted SQLite history briefing into state.
            └─> intent_router_agent (LlmAgent — FAST tier: gemini-3.5-flash-lite)
                  • Emits structured ``IntentRoute`` (intent + complexity).
                  └─> dispatch_route (FunctionNode)
                        • Applies deterministic state guardrails + ``ModelRoutingPolicy``
                          to select both specialist agent and Gemini model tier.
                        ├─["plan_session"]──> session_planner_agent
                        │     (LlmAgent — STANDARD/REASONING dynamic routing via
                        │      before_model_callback; tools: find_drills,
                        │      get_recent_results, propose_and_validate_plan,
                        │      PreloadMemoryTool)
                        ├─["log_result"]────> result_logger_agent
                        │     (LlmAgent — STANDARD tier; tools: draft_practice_result,
                        │      confirm_practice_result, get_recent_results)
                        ├─["progress_query"]> progress_analyst_agent
                        │     (LlmAgent — FAST tier; tools: get_recent_results,
                        │      find_drills, PreloadMemoryTool)
                        └─["__DEFAULT__"]───> session_planner_agent
                              └─(all branches converge)─> verify_and_emit_plan (FunctionNode)
                                    Deterministic Python post-validation guard enforcing
                                    duration, equipment, and solo/partner eligibility.
"""

from __future__ import annotations

import json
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
from app.model_router import (
    DEFAULT_ROUTING_POLICY,
    FAST_MODEL,
    REASONING_MODEL,
    STANDARD_MODEL,
    IntentRoute,
    apply_strategic_model_routing,
)
from app.observability import TRACE_RECORDER, CoachObservabilityPlugin
from app.pii import scrub_text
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

# Keep MODEL alias for backward compatibility with tooling/scripts.
MODEL = STANDARD_MODEL

ROUTER_INSTRUCTION = """You are the intake intent & complexity router for **RallyForm Practice Coach**.

Current Session Context:
{session_context_summary}

Classify the player's latest message into one of three intents:
- `plan_session`: Asking to plan a badminton practice session, adapt/replan an existing session (e.g., "My partner canceled", "I only have 15 minutes now", equipment limits), or answering a follow-up constraint question for a plan.
- `log_result`: Reporting practice scores/outcomes (e.g., "7 of 20 serves landed...", "21 of 20 serves..."), or confirming/canceling a pending result draft.
- `progress_query`: Asking about saved practice history, comparable progress trends, available drills without requesting a full plan, or general badminton coaching Q&A.

Also classify `complexity`:
- `complex`: Mid-conversation replanning, multiple simultaneous constraints (time + mode + equipment exclusions), or adapting based on recorded practice history.
- `simple`: Straightforward single-step requests, score logging, or quick lookups.

Return ONLY the structured `IntentRoute` JSON."""

PLANNER_INSTRUCTION = """You are the **Session Planner Specialist** inside RallyForm Practice Coach, a practical badminton coach for recreational players.

Current Session Context & Persisted Practice History:
{session_context_summary}

Strict Planning Rules:
1. **Capture Constraints & Focused Follow-Ups:**
   - Track skill goal (`short_serve` or `footwork`), level (`beginner`, `intermediate`, `advanced`), available minutes, practice mode (`solo` or `partner`), and equipment limits.
   - If a missing detail determines drill eligibility (e.g., missing skill goal, missing time, or unclear solo vs. partner), ask ONE brief focused follow-up question.
   - If only level is omitted and enough details exist to plan, default sensibly to `intermediate`.

2. **Always Ground Plans in Tools & History:**
   - ALWAYS call `get_recent_results` for the relevant `skill_area` before building or adapting a plan:
     * **Empty history (`has_history_for_skill=False`):** design a **baseline session** and explicitly note that this first session establishes a measurable baseline.
     * **Low score (`coaching_signal='simplify'`):** keep the skill goal, simplify drill setup (e.g., after `7/20` short serves with misses going long, keep the serve-placement goal, use ONE target zone like `srv_solo_single_zone_t`, and explicitly reference the recorded `7/20` result and long misses).
     * **Mid score (`coaching_signal='repeat'`):** repeat the same drill & scoring setup.
     * **Strong score (`coaching_signal='progress'`):** progress to a harder drill or second target zone.
   - ALWAYS call `find_drills` to inspect eligible drills and exclusion reasons. Never invent drill IDs.
   - ALWAYS call `propose_and_validate_plan` before presenting a plan. Include warm-up and rest blocks in `blocks_json` so `total_minutes <= available_minutes`.
   - If `find_drills` returns zero eligible drills or `propose_and_validate_plan` returns `validation_failed`, adjust and re-validate OR explain clearly what prevents a valid plan and offer a feasible adjustment.

3. **Conversational Replanning (Preserve Unchanged Constraints):**
   - For follow-ups like "My partner canceled" or "I only have 15 minutes now", preserve the original skill goal and untouched constraints, re-run `find_drills` and `propose_and_validate_plan`, pass a crisp one-sentence `change_summary`, and open your response with that one-sentence explanation.

4. **Readable Plan Presentation:**
   - Show time budget (`total_minutes / available_minutes min`), mode, level, and personalization note (baseline or specific recorded result).
   - List every block in order (warm-up, drills, rest) with minutes, concise instructions, and measurable targets."""

RESULT_LOGGER_INSTRUCTION = """You are the **Result Logger Specialist** inside RallyForm Practice Coach.

Current Session Context & Persisted Practice History:
{session_context_summary}

Strict Result Logging & Human-in-the-Loop Confirmation Rules:
1. When the player reports practice outcomes (e.g., "7 of 20 serves landed in the target. Most misses went long." or "21 of 20 serves..."), ALWAYS call `draft_practice_result`.
2. Never assume a score is valid without calling `draft_practice_result`:
   - If `draft_practice_result` returns `invalid_result` (e.g., 21/20 where successes exceed attempts), clearly explain why it was rejected and ask for corrected numbers. NEVER call `confirm_practice_result`.
   - If `draft_practice_result` returns `awaiting_confirmation`, clearly show the parsed drill name, score, unit, and miss pattern, and explicitly ask the player to confirm before saving to the database.
3. Only call `confirm_practice_result(confirm=True)` after the player explicitly confirms saving a pending draft (or `confirm=False` if they ask to discard/cancel it).
4. If the player retries confirming the same result, acknowledge that idempotent persistence kept a single record (`deduplicated=True`)."""

PROGRESS_ANALYST_INSTRUCTION = """You are the **Progress Analyst Specialist** inside RallyForm Practice Coach.

Current Session Context & Persisted Practice History:
{session_context_summary}

Strict Progress & Q&A Rules:
1. Always call `get_recent_results` to inspect persisted practice records and `comparable_groups`.
2. Compare results ONLY when `drill_id` and `scoring_setup_key` match — never mix incompatible scoring setups into one trend.
3. If `has_history_for_skill` is False, explain that no sessions are logged yet and offer to start a baseline session.
4. Keep coaching explanations concise, actionable, and grounded in recorded numbers (or catalog drills from `find_drills`)."""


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


# ---------------------------------------------------------------------------
# Deterministic ADK 2.0 Workflow Nodes
# ---------------------------------------------------------------------------


def load_session_context(node_input: Any, ctx: Context) -> Event:
    """Pre-node: scrub PII, initialize constraints, and load SQLite history briefing."""
    raw_text = _extract_user_text(node_input)
    clean_text, redaction = scrub_text(raw_text)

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
    has_prior_history = bool(store.list_results(player_id=player_id, limit=1))

    state_delta: dict[str, Any] = {
        "player_id": player_id,
        "session_constraints": constraints,
        "session_context_summary": summary,
        "current_user_text": clean_text,
        "has_prior_history": has_prior_history,
        "last_input_pii_redacted": redaction.has_redactions,
    }
    return Event(output=clean_text, state=state_delta)


def dispatch_route(node_input: IntentRoute | dict[str, Any], ctx: Context) -> Event:
    """Deterministic dispatcher resolving specialist branch + strategic model tier."""
    parsed_route = (
        node_input
        if isinstance(node_input, IntentRoute)
        else IntentRoute.model_validate(node_input)
    )
    user_text = str(ctx.state.get("current_user_text") or "")
    has_active_plan = isinstance(ctx.state.get("active_plan"), dict) and bool(
        ctx.state.get("active_plan")
    )
    has_pending_draft = isinstance(ctx.state.get("pending_result_draft"), dict) and bool(
        ctx.state.get("pending_result_draft")
    )
    has_prior_history = bool(ctx.state.get("has_prior_history", False))

    decision = DEFAULT_ROUTING_POLICY.resolve(
        route=parsed_route,
        user_text=user_text,
        has_active_plan=has_active_plan,
        has_pending_draft=has_pending_draft,
        has_prior_history=has_prior_history,
    )

    TRACE_RECORDER.record(
        "intent_dispatched",
        session_id=ctx.session.id,
        intent=decision.intent,
        complexity=decision.complexity,
        target_agent=decision.target_agent,
        model_tier=decision.model_tier,
        model_name=decision.model_name,
        reason=decision.reason,
    )

    return Event(
        output=user_text,
        route=decision.intent,
        state={
            "last_intent_route": parsed_route.model_dump(),
            "model_route_decision": decision.model_dump(),
        },
    )


def verify_and_emit_plan(node_input: Any, ctx: Context) -> Iterator[Event]:
    """Deterministic post-validation guard executed after every specialist branch.

    Re-checks any ``active_plan`` stored in session state against the current
    constraints using ``app.validation.validate_plan``. Guarantees that no plan
    violating duration, equipment, or solo/partner rules ever passes silently.
    """
    raw_plan = ctx.state.get("active_plan")
    raw_constraints = ctx.state.get("session_constraints") or {}
    pending_draft = ctx.state.get("pending_result_draft")
    routing_decision = ctx.state.get("model_route_decision")
    reply_text, _ = scrub_text(_extract_user_text(node_input))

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
                    "routing": routing_decision,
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
                "routing": routing_decision,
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
            "routing": routing_decision,
        }
    )


# ---------------------------------------------------------------------------
# Multi-Agent Specialists (Strategic Multi-Tier Model Allocation)
# ---------------------------------------------------------------------------

intent_router_agent = Agent(
    name="intent_router_agent",
    model=Gemini(
        model=FAST_MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    mode="single_turn",
    include_contents="default",
    description=(
        "Fast intake classifier routing each turn to the appropriate specialist "
        "(session planner, result logger, or progress analyst) and complexity tier."
    ),
    instruction=ROUTER_INSTRUCTION,
    generate_content_config=types.GenerateContentConfig(temperature=0.0),
    output_schema=IntentRoute,
    output_key="last_intent_route",
)

session_planner_agent = Agent(
    name="session_planner_agent",
    model=Gemini(
        model=STANDARD_MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    mode="single_turn",
    include_contents="default",
    description=(
        "Practice planning & replanning specialist with dynamic model routing "
        "(standard flash for baseline plans, reasoning tier for complex replanning "
        "and history-driven adaptations)."
    ),
    instruction=PLANNER_INSTRUCTION,
    generate_content_config=types.GenerateContentConfig(temperature=0.2),
    tools=[
        find_drills,
        get_recent_results,
        propose_and_validate_plan,
        PreloadMemoryTool(),
    ],
    before_model_callback=apply_strategic_model_routing,
    after_agent_callback=generate_memories_callback,
)

result_logger_agent = Agent(
    name="result_logger_agent",
    model=Gemini(
        model=STANDARD_MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    mode="single_turn",
    include_contents="default",
    description=(
        "Result parsing, score validation, and human-in-the-loop confirmation "
        "specialist ensuring invalid scores are rejected and saves are idempotent."
    ),
    instruction=RESULT_LOGGER_INSTRUCTION,
    generate_content_config=types.GenerateContentConfig(temperature=0.0),
    tools=[
        draft_practice_result,
        confirm_practice_result,
        get_recent_results,
    ],
    before_model_callback=apply_strategic_model_routing,
    after_agent_callback=generate_memories_callback,
)

progress_analyst_agent = Agent(
    name="progress_analyst_agent",
    model=Gemini(
        model=FAST_MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    mode="single_turn",
    include_contents="default",
    description=(
        "Fast-tier progress analyst answering comparable-only trend questions "
        "and quick badminton coaching queries."
    ),
    instruction=PROGRESS_ANALYST_INSTRUCTION,
    generate_content_config=types.GenerateContentConfig(temperature=0.2),
    tools=[
        get_recent_results,
        find_drills,
        PreloadMemoryTool(),
    ],
    before_model_callback=apply_strategic_model_routing,
    after_agent_callback=generate_memories_callback,
)

# Compatibility alias pointing to the primary planning specialist.
coach_agent = session_planner_agent


# ---------------------------------------------------------------------------
# ADK 2.0 Multi-Agent Graph Workflow — root_agent & App container
# ---------------------------------------------------------------------------

observability_plugin = CoachObservabilityPlugin()

root_agent = Workflow(
    # Keep in sync with create_params.root_agent_name in agents-cli-manifest.yaml.
    name="rallyform_coach",
    description=(
        "RallyForm Practice Coach: ADK 2.0 multi-agent graph workflow with fast "
        "intent routing, strategic multi-tier Gemini model routing, specialized "
        "planner/logger/analyst agents, active PII scrubbing, and deterministic "
        "Python validation guard nodes."
    ),
    edges=[
        ("START", load_session_context, intent_router_agent, dispatch_route),
        (
            dispatch_route,
            {
                "plan_session": session_planner_agent,
                "log_result": result_logger_agent,
                "progress_query": progress_analyst_agent,
                "__DEFAULT__": session_planner_agent,
            },
        ),
        (session_planner_agent, verify_and_emit_plan),
        (result_logger_agent, verify_and_emit_plan),
        (progress_analyst_agent, verify_and_emit_plan),
    ],
)

app = App(
    root_agent=root_agent,
    name="app",
    plugins=[observability_plugin],
    events_compaction_config=build_events_compaction_config(FAST_MODEL),
    resumability_config=ResumabilityConfig(is_resumable=True),
)

__all__ = [
    "FAST_MODEL",
    "MODEL",
    "REASONING_MODEL",
    "STANDARD_MODEL",
    "app",
    "coach_agent",
    "dispatch_route",
    "intent_router_agent",
    "load_session_context",
    "observability_plugin",
    "progress_analyst_agent",
    "result_logger_agent",
    "root_agent",
    "session_planner_agent",
    "verify_and_emit_plan",
]
