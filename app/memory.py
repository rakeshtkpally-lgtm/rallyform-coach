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

"""Context & memory configuration: session state, compaction, and cross-session recall.

Implements three complementary layers:
1. Short-term ADK session state (constraints, active plan, pending result draft)
   so conversational replanning preserves untouched constraints.
2. Token-based ``EventsCompactionConfig`` to keep long coaching conversations
   within context limits.
3. Cross-session memory hook (``generate_memories_callback`` + ``PreloadMemoryTool``
   adapted from ``core/python/cross-session-memory``) backed by Vertex AI Memory
   Bank when deployed or ``InMemoryMemoryService`` locally — paired with SQLite
   persistence (``app/storage.py``) for durable cross-restart practice logs.
"""

from __future__ import annotations

import logging
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.apps.app import EventsCompactionConfig
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
from google.adk.models import Gemini
from google.genai import types

from app.catalog import normalize_equipment_list, normalize_skill_area
from app.schemas import SessionConstraints
from app.storage import PracticeStore

logger = logging.getLogger("rallyform.memory")

DEFAULT_PLAYER_ID = "default_player"


def merge_constraints(
    existing: dict[str, Any] | SessionConstraints | None,
    *,
    skill_goal: str = "",
    skill_area: str = "",
    level: str = "",
    mode: str = "",
    available_minutes: int = 0,
    available_equipment_csv: str = "",
    unavailable_equipment_csv: str = "",
    focus_notes: str = "",
) -> SessionConstraints:
    """Merge newly specified constraints onto existing session state.

    Any empty/zero field preserves the previously stored value so follow-ups
    like 'My partner canceled' or 'I only have 15 minutes now' keep the
    original skill goal, level, and equipment constraints intact.
    """
    base = (
        existing
        if isinstance(existing, SessionConstraints)
        else SessionConstraints.model_validate(existing or {})
    )
    data = base.model_dump()

    if skill_goal.strip():
        data["skill_goal"] = skill_goal.strip()
        inferred = normalize_skill_area(skill_goal)
        if inferred and not skill_area.strip():
            data["skill_area"] = inferred

    if skill_area.strip():
        norm_area = normalize_skill_area(skill_area)
        if norm_area:
            data["skill_area"] = norm_area

    if level.strip():
        lv = level.strip().lower()
        if lv in ("beginner", "intermediate", "advanced"):
            data["level"] = lv

    if mode.strip():
        m = mode.strip().lower()
        if m in ("solo", "partner"):
            data["mode"] = m

    if available_minutes > 0:
        data["available_minutes"] = int(available_minutes)

    if available_equipment_csv.strip():
        avail = normalize_equipment_list(available_equipment_csv.split(","))
        data["available_equipment"] = avail
        # If the player explicitly states they now have an item, remove it from unavailable.
        data["unavailable_equipment"] = [
            eq for eq in data.get("unavailable_equipment", []) if eq not in avail
        ]

    if unavailable_equipment_csv.strip():
        newly_unavail = normalize_equipment_list(unavailable_equipment_csv.split(","))
        merged_unavail = list(
            dict.fromkeys([*(data.get("unavailable_equipment") or []), *newly_unavail])
        )
        data["unavailable_equipment"] = merged_unavail
        if data.get("available_equipment") is not None:
            data["available_equipment"] = [
                eq for eq in data["available_equipment"] if eq not in merged_unavail
            ]

    if focus_notes.strip():
        data["focus_notes"] = focus_notes.strip()

    return SessionConstraints.model_validate(data)


def build_session_context_summary(
    *,
    player_id: str,
    constraints: dict[str, Any],
    active_plan: dict[str, Any] | None,
    pending_draft: dict[str, Any] | None,
    store: PracticeStore,
) -> str:
    """Build a compact state + persistent-history briefing injected into the prompt."""
    lines: list[str] = [f"Player ID: {player_id}"]

    c = SessionConstraints.model_validate(constraints or {})
    lines.append(
        "Current Session Constraints: "
        f"skill_goal={c.skill_goal or 'unset'}, "
        f"skill_area={c.skill_area or 'unset'}, "
        f"level={c.level or 'unset'}, "
        f"mode={c.mode or 'unset'}, "
        f"available_minutes={c.available_minutes or 'unset'}, "
        f"available_equipment={c.available_equipment if c.available_equipment is not None else 'standard court gear'}, "
        f"unavailable_equipment={c.unavailable_equipment or 'none'}."
    )

    if active_plan:
        block_brief = ", ".join(
            f"{b.get('title')} ({b.get('minutes')}m)"
            for b in active_plan.get("blocks", [])
        )
        lines.append(
            f"Active Validated Plan ({active_plan.get('plan_id')}): "
            f"{active_plan.get('mode')} | {active_plan.get('total_minutes')}/"
            f"{active_plan.get('available_minutes')} min | Blocks: {block_brief}."
        )
    else:
        lines.append("Active Validated Plan: none yet.")

    if pending_draft:
        lines.append(
            f"Pending Unconfirmed Result Draft ({pending_draft.get('draft_id')}): "
            f"{pending_draft.get('drill_name')} — "
            f"{pending_draft.get('successes')}/{pending_draft.get('attempts')} "
            f"(miss_pattern={pending_draft.get('miss_pattern')}). Awaiting player confirmation."
        )

    # Compact cross-restart history snapshot from SQLite for both supported skills.
    for area in ("short_serve", "footwork"):
        progress = store.get_progress_summary(
            player_id=player_id, skill_area=area, limit=5
        )
        if progress.has_history_for_skill:
            lines.append(
                f"Persisted History [{area}]: signal={progress.coaching_signal} | "
                f"{progress.coaching_explanation}"
            )
        else:
            lines.append(
                f"Persisted History [{area}]: empty (offer a baseline session)."
            )

    return "\n".join(lines)


async def generate_memories_callback(
    callback_context: CallbackContext,
) -> types.Content | None:
    """Persist session facts/preferences to ADK MemoryService when configured.

    Adapted from ``core/python/cross-session-memory``: safely no-ops when a
    lightweight unit test runner has ``memory_service=None``.
    """
    inv_ctx = getattr(callback_context, "_invocation_context", None)
    if inv_ctx is None or getattr(inv_ctx, "memory_service", None) is None:
        return None
    try:
        await callback_context.add_session_to_memory()
    except Exception as exc:  # pragma: no cover - defensive runtime guard
        logger.warning("Skipping memory persistence on this turn: %s", exc)
    return None


def build_events_compaction_config(model_name: str) -> EventsCompactionConfig:
    """Configure token-based event compaction to avoid long-session context overflow."""
    return EventsCompactionConfig(
        token_threshold=24000,
        event_retention_size=6,
        summarizer=LlmEventSummarizer(
            llm=Gemini(
                model=model_name,
                retry_options=types.HttpRetryOptions(attempts=2),
            )
        ),
    )
