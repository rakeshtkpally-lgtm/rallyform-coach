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

"""Observability & tracing: OpenTelemetry spans, active PII scrubbing, and BasePlugin traces.

Complements Cloud Trace / Prompt-Response Logging (wired in ``fast_api_app.py``
and ``deployment/terraform/*/telemetry.tf``) with:
- Active PII & secret scrubbing across user inputs, model outputs, tool payloads,
  structured JSON logs, and OpenTelemetry span attributes (``app/pii.py``)
- Model routing telemetry (agent, model tier, model ID, routing rationale)
- An in-process redacted trace ring buffer exposed at ``GET /api/traces``
"""

from __future__ import annotations

import collections
import datetime
import json
import logging
import os
import threading
import time
from typing import Any

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types
from opentelemetry import trace

from app.pii import scrub_content, scrub_payload, scrub_text

logger = logging.getLogger("rallyform.observability")
tracer = trace.get_tracer("rallyform.coach")


class TraceRecorder:
    """Thread-safe ring buffer of actively PII-scrubbed structured trace events."""

    def __init__(self, max_events: int = 250) -> None:
        self._lock = threading.Lock()
        self._events: collections.deque[dict[str, Any]] = collections.deque(
            maxlen=max_events
        )

    def record(self, event_type: str, **fields: Any) -> dict[str, Any]:
        scrubbed_fields, redaction = scrub_payload(fields)
        entry: dict[str, Any] = {
            "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
            "event_type": event_type,
            **scrubbed_fields,
        }
        if redaction.has_redactions:
            entry["pii_redacted"] = True
            entry["pii_redacted_count"] = redaction.redacted_count
            entry["pii_categories"] = redaction.sorted_categories()

        with self._lock:
            self._events.append(entry)

        if os.getenv("RALLYFORM_LOG_JSON", "true").lower() in ("1", "true", "yes"):
            logger.info(json.dumps(entry, default=str))
        return entry

    def recent(
        self, *, limit: int = 50, session_id: str | None = None
    ) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._events)
        if session_id:
            items = [e for e in items if e.get("session_id") == session_id]
        return items[-limit:]

    def clear(self) -> None:
        with self._lock:
            self._events.clear()


TRACE_RECORDER = TraceRecorder()


def _summarize_args(args: dict[str, Any]) -> dict[str, Any]:
    """Scrub and truncate tool arguments before writing them to traces or logs."""
    scrubbed, _ = scrub_payload(args or {})
    summary: dict[str, Any] = {}
    for k, v in scrubbed.items():
        if isinstance(v, str) and len(v) > 160:
            summary[k] = f"{v[:157]}..."
        else:
            summary[k] = v
    return summary


class CoachObservabilityPlugin(BasePlugin):
    """Runner/App-wide ADK plugin enforcing active PII scrubbing & structured telemetry.

    Attached to ``App(plugins=[...])`` so every workflow node, specialist agent,
    LLM call, and tool execution is actively scrubbed and traced consistently
    across ADK Web, CLI, A2A, and REST.
    """

    def __init__(self, recorder: TraceRecorder | None = None) -> None:
        super().__init__(name="rallyform_observability")
        self._recorder = recorder or TRACE_RECORDER
        self._timers: dict[str, float] = {}
        self._lock = threading.Lock()

    def _start_timer(self, key: str) -> None:
        with self._lock:
            self._timers[key] = time.perf_counter()

    def _stop_timer_ms(self, key: str) -> float:
        with self._lock:
            started = self._timers.pop(key, None)
        if started is None:
            return 0.0
        return round((time.perf_counter() - started) * 1000.0, 2)

    async def on_user_message_callback(
        self,
        *,
        invocation_context: InvocationContext,
        user_message: types.Content,
    ) -> types.Content | None:
        """Actively scrub PII/secrets from user input before session storage or LLM calls."""
        session_id = invocation_context.session.id
        scrubbed_content, redaction = scrub_content(user_message)
        effective_msg = scrubbed_content or user_message
        preview_raw = " ".join(
            p.text for p in (effective_msg.parts or []) if getattr(p, "text", None)
        ).strip()
        preview_clean, _ = scrub_text(preview_raw[:140])

        with tracer.start_as_current_span("rallyform.pii_scrub_input") as span:
            span.set_attribute("rallyform.session_id", session_id)
            span.set_attribute("rallyform.pii.redacted", redaction.has_redactions)
            span.set_attribute("rallyform.pii.count", redaction.redacted_count)
            if redaction.has_redactions:
                span.set_attribute(
                    "rallyform.pii.categories",
                    ",".join(redaction.sorted_categories()),
                )

        self._recorder.record(
            "user_message",
            session_id=session_id,
            invocation_id=invocation_context.invocation_id,
            text_preview=preview_clean,
            pii_redacted=redaction.has_redactions,
            pii_categories=redaction.sorted_categories(),
        )
        # Returning modified Content replaces the incoming user message before
        # ADK persists it into session history or sends it to any LLM agent.
        if redaction.has_redactions and scrubbed_content is not None:
            return scrubbed_content
        return None

    async def before_run_callback(
        self, *, invocation_context: InvocationContext
    ) -> types.Content | None:
        self._start_timer(f"run:{invocation_context.invocation_id}")
        self._recorder.record(
            "run_start",
            session_id=invocation_context.session.id,
            invocation_id=invocation_context.invocation_id,
            app_name=invocation_context.app_name,
        )
        return None

    async def after_run_callback(
        self, *, invocation_context: InvocationContext
    ) -> None:
        latency_ms = self._stop_timer_ms(f"run:{invocation_context.invocation_id}")
        with tracer.start_as_current_span("rallyform.workflow_run") as span:
            span.set_attribute("rallyform.session_id", invocation_context.session.id)
            span.set_attribute("rallyform.latency_ms", latency_ms)
        self._recorder.record(
            "run_complete",
            session_id=invocation_context.session.id,
            invocation_id=invocation_context.invocation_id,
            latency_ms=latency_ms,
        )

    async def before_agent_callback(
        self, *, agent: BaseAgent, callback_context: CallbackContext
    ) -> types.Content | None:
        key = f"agent:{callback_context.invocation_id}:{agent.name}"
        self._start_timer(key)
        self._recorder.record(
            "agent_start",
            session_id=callback_context.session.id,
            invocation_id=callback_context.invocation_id,
            agent_name=agent.name,
        )
        return None

    async def after_agent_callback(
        self, *, agent: BaseAgent, callback_context: CallbackContext
    ) -> types.Content | None:
        key = f"agent:{callback_context.invocation_id}:{agent.name}"
        latency_ms = self._stop_timer_ms(key)
        self._recorder.record(
            "agent_complete",
            session_id=callback_context.session.id,
            invocation_id=callback_context.invocation_id,
            agent_name=agent.name,
            latency_ms=latency_ms,
        )
        return None

    async def before_model_callback(
        self, *, callback_context: CallbackContext, llm_request: LlmRequest
    ) -> LlmResponse | None:
        agent_name = getattr(callback_context, "agent_name", "unknown")
        self._start_timer(f"model:{callback_context.invocation_id}:{agent_name}")
        self._recorder.record(
            "model_request",
            session_id=callback_context.session.id,
            invocation_id=callback_context.invocation_id,
            agent_name=agent_name,
            model=getattr(llm_request, "model", ""),
        )
        return None

    async def after_model_callback(
        self, *, callback_context: CallbackContext, llm_response: LlmResponse
    ) -> LlmResponse | None:
        """Trace model latency/tools and actively scrub any PII/secrets in model output."""
        agent_name = getattr(callback_context, "agent_name", "unknown")
        latency_ms = self._stop_timer_ms(
            f"model:{callback_context.invocation_id}:{agent_name}"
        )
        parts = (llm_response.content.parts if llm_response.content else None) or []
        tool_calls = [
            p.function_call.name
            for p in parts
            if getattr(p, "function_call", None) and p.function_call.name
        ]

        scrubbed_content, redaction = scrub_content(llm_response.content)
        self._recorder.record(
            "model_response",
            session_id=callback_context.session.id,
            invocation_id=callback_context.invocation_id,
            agent_name=agent_name,
            latency_ms=latency_ms,
            requested_tools=tool_calls,
            output_pii_redacted=redaction.has_redactions,
            output_pii_categories=redaction.sorted_categories(),
        )
        if redaction.has_redactions and scrubbed_content is not None:
            return llm_response.model_copy(update={"content": scrubbed_content})
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        key = f"tool:{tool_context.invocation_id}:{tool.name}"
        self._start_timer(key)
        self._recorder.record(
            "tool_call",
            session_id=tool_context.session.id,
            invocation_id=tool_context.invocation_id,
            tool_name=tool.name,
            args=_summarize_args(tool_args),
        )
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        key = f"tool:{tool_context.invocation_id}:{tool.name}"
        latency_ms = self._stop_timer_ms(key)
        status = result.get("status") if isinstance(result, dict) else "ok"
        with tracer.start_as_current_span(f"rallyform.tool.{tool.name}") as span:
            span.set_attribute("rallyform.tool.name", tool.name)
            span.set_attribute("rallyform.tool.status", str(status))
            span.set_attribute("rallyform.tool.latency_ms", latency_ms)
        self._recorder.record(
            "tool_result",
            session_id=tool_context.session.id,
            invocation_id=tool_context.invocation_id,
            tool_name=tool.name,
            status=status,
            latency_ms=latency_ms,
        )
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, Any] | None:
        key = f"tool:{tool_context.invocation_id}:{tool.name}"
        latency_ms = self._stop_timer_ms(key)
        safe_error, _ = scrub_text(str(error))
        self._recorder.record(
            "tool_error",
            session_id=tool_context.session.id,
            invocation_id=tool_context.invocation_id,
            tool_name=tool.name,
            error=safe_error,
            latency_ms=latency_ms,
        )
        return None
