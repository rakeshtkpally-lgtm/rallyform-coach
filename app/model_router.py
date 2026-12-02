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

"""Strategic multi-tier model routing for RallyForm Practice Coach.

Routes tasks across three Gemini model tiers based on intent and reasoning
complexity so lightweight classification/summaries stay fast and low-cost while
complex multi-constraint replanning and history-driven personalization escalate
to a higher-reasoning model:

- ``fast``      (default: ``gemini-3.5-flash-lite``) — Intent routing, progress
  summaries, quick coaching Q&A, and background event compaction.
- ``standard``  (default: ``gemini-3.8-flash``)      — Structured result logging
  & confirmation, plus straightforward single-constraint baseline planning.
- ``reasoning`` (default: ``gemini-3.1-pro-preview``) — Complex multi-constraint
  planning, mid-conversation replanning (e.g., partner canceled + time cut),
  equipment trade-offs, and history-adapted session design.
"""

from __future__ import annotations

import os
from typing import Literal

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from pydantic import BaseModel, Field

from app.observability import TRACE_RECORDER, tracer

IntentType = Literal["plan_session", "log_result", "progress_query"]
ComplexityTier = Literal["simple", "complex"]
ModelTier = Literal["fast", "standard", "reasoning"]

FAST_MODEL = os.getenv("FAST_MODEL", "gemini-3.5-flash-lite")
STANDARD_MODEL = os.getenv("STANDARD_MODEL", os.getenv("MODEL_NAME", "gemini-3.8-flash"))
REASONING_MODEL = os.getenv("REASONING_MODEL", "gemini-3.1-pro-preview")

_REPLAN_CUES: tuple[str, ...] = (
    "canceled",
    "cancelled",
    "only have",
    "instead",
    "switch",
    "change",
    "don't have",
    "no markers",
    "no cones",
    "no shuttles",
    "without",
    "shorter",
    "less time",
    "now alone",
    "partner",
)

_CONFIRM_CUES: tuple[str, ...] = (
    "confirm",
    "yes",
    "save it",
    "looks good",
    "cancel",
    "discard",
    "don't save",
)


class IntentRoute(BaseModel):
    """Structured classification emitted by ``intent_router_agent``."""

    intent: IntentType = Field(
        description=(
            "'plan_session' to plan or adapt/replan a practice session; "
            "'log_result' to report, parse, validate, or confirm practice drill scores; "
            "'progress_query' to view past results, compare trends, or ask general badminton Q&A."
        )
    )
    complexity: ComplexityTier = Field(
        description=(
            "'complex' when combining multiple constraints (replanning mid-session, "
            "equipment exclusions, history-driven personalization, or tight time trade-offs); "
            "'simple' for straightforward single-step requests."
        )
    )
    reason: str = Field(
        description="One-line justification for the chosen specialist and complexity tier."
    )


class ModelRouteDecision(BaseModel):
    """Resolved specialist agent and strategic model tier for the current turn."""

    intent: IntentType
    complexity: ComplexityTier
    target_agent: str
    model_tier: ModelTier
    model_name: str
    reason: str


class ModelRoutingPolicy:
    """Deterministic policy mapping intent + session state to specialist & model tier."""

    def __init__(
        self,
        *,
        fast_model: str = FAST_MODEL,
        standard_model: str = STANDARD_MODEL,
        reasoning_model: str = REASONING_MODEL,
    ) -> None:
        self.fast_model = fast_model
        self.standard_model = standard_model
        self.reasoning_model = reasoning_model

    def resolve(
        self,
        *,
        route: IntentRoute,
        user_text: str,
        has_active_plan: bool,
        has_pending_draft: bool,
        has_prior_history: bool,
    ) -> ModelRouteDecision:
        """Apply deterministic state guardrails and pick specialist + model tier."""
        lower = user_text.strip().lower()
        intent: IntentType = route.intent
        complexity: ComplexityTier = route.complexity
        reasons: list[str] = [route.reason.strip()] if route.reason.strip() else []

        # Guardrail 1: Active pending draft + explicit confirmation/cancellation
        # always routes directly to result_logger_agent.
        if has_pending_draft and any(cue in lower for cue in _CONFIRM_CUES):
            intent = "log_result"
            complexity = "simple"
            reasons.append("active pending result draft awaiting confirmation")

        # Guardrail 2: Mid-session replanning, equipment exclusions, or prior
        # practice history personalization escalates planner to reasoning tier.
        if intent == "plan_session":
            is_replan = has_active_plan and any(cue in lower for cue in _REPLAN_CUES)
            has_equipment_constraint = any(
                k in lower for k in ("no markers", "no cones", "no shuttles", "only have my", "without")
            )
            if is_replan or has_equipment_constraint or has_prior_history:
                complexity = "complex"
                if is_replan:
                    reasons.append("mid-conversation replanning with state preservation")
                if has_equipment_constraint:
                    reasons.append("equipment eligibility trade-off")
                if has_prior_history:
                    reasons.append("personalizing from persisted practice history")

        if intent == "log_result":
            return ModelRouteDecision(
                intent="log_result",
                complexity=complexity,
                target_agent="result_logger_agent",
                model_tier="standard",
                model_name=self.standard_model,
                reason="; ".join(reasons) or "Structured score parsing and confirmation",
            )

        if intent == "progress_query":
            return ModelRouteDecision(
                intent="progress_query",
                complexity=complexity,
                target_agent="progress_analyst_agent",
                model_tier="fast",
                model_name=self.fast_model,
                reason="; ".join(reasons) or "Low-latency progress summary and Q&A",
            )

        # intent == "plan_session"
        if complexity == "complex":
            return ModelRouteDecision(
                intent="plan_session",
                complexity="complex",
                target_agent="session_planner_agent",
                model_tier="reasoning",
                model_name=self.reasoning_model,
                reason="; ".join(reasons) or "Complex multi-constraint practice planning",
            )

        return ModelRouteDecision(
            intent="plan_session",
            complexity="simple",
            target_agent="session_planner_agent",
            model_tier="standard",
            model_name=self.standard_model,
            reason="; ".join(reasons) or "Standard baseline practice planning",
        )


DEFAULT_ROUTING_POLICY = ModelRoutingPolicy()


async def apply_strategic_model_routing(
    callback_context: CallbackContext, llm_request: LlmRequest
) -> LlmResponse | None:
    """ADK ``before_model_callback`` dynamically applying the routed Gemini tier."""
    raw_decision = callback_context.state.get("model_route_decision")
    if not isinstance(raw_decision, dict):
        return None

    target_model = str(raw_decision.get("model_name") or "").strip()
    target_tier = str(raw_decision.get("model_tier") or "standard")
    target_agent = str(raw_decision.get("target_agent") or "")
    reason = str(raw_decision.get("reason") or "")

    if target_model:
        llm_request.model = target_model

    with tracer.start_as_current_span("rallyform.model_routing") as span:
        span.set_attribute("rallyform.session_id", callback_context.session.id)
        span.set_attribute("rallyform.model_routing.agent", target_agent)
        span.set_attribute("rallyform.model_routing.tier", target_tier)
        span.set_attribute("rallyform.model_routing.model", llm_request.model or "")

    TRACE_RECORDER.record(
        "model_routed",
        session_id=callback_context.session.id,
        invocation_id=callback_context.invocation_id,
        agent_name=target_agent,
        model_tier=target_tier,
        model=llm_request.model,
        reason=reason,
    )
    return None
