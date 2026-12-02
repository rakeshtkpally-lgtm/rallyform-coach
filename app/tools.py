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

"""ADK FunctionTools for RallyForm Practice Coach.

All tool signatures use strict type hints with NO default values (per ADK
function-calling schema rules) and return JSON-serializable dictionaries.
Deterministic eligibility checks, time-limit enforcement, score validation,
and SQLite writes live in ``catalog.py``, ``validation.py``, and ``storage.py``.
"""

from __future__ import annotations

import datetime
import json
import uuid
from typing import Any

from google.adk.tools import ToolContext

from app.catalog import (
    filter_drills,
    get_drill_by_id,
    load_catalog,
    normalize_equipment_list,
    normalize_skill_area,
)
from app.memory import DEFAULT_PLAYER_ID, merge_constraints
from app.observability import TRACE_RECORDER
from app.schemas import (
    PlanBlock,
    PracticePlan,
    PracticeResultDraft,
    SkillArea,
    SkillLevel,
)
from app.storage import get_store
from app.validation import (
    MIN_FEASIBLE_SESSION_MINUTES,
    parse_result_entry,
    validate_plan,
)


def find_drills(
    skill_area: str,
    level: str,
    mode: str,
    available_minutes: int,
    available_equipment_csv: str,
    unavailable_equipment_csv: str,
) -> dict[str, Any]:
    """Find eligible badminton drills from the curated JSON catalog.

    Filters drills deterministically by skill area, level, solo/partner mode,
    duration feasibility, and equipment availability. Also returns excluded
    drills with explicit reasons so the coach can explain exclusions.

    Args:
        skill_area: Skill focus ('short_serve', 'footwork', or '' for all).
        level: Player level ('beginner', 'intermediate', 'advanced', or '' for any).
        mode: Practice mode ('solo', 'partner', or '' for any).
        available_minutes: Total minutes available (pass 0 if not yet specified).
        available_equipment_csv: Comma-separated equipment the player has (or '' if standard gear assumed).
        unavailable_equipment_csv: Comma-separated equipment explicitly unavailable (or '' if none).

    Returns:
        Dictionary with eligible drills, excluded drills with reasons, and feasibility advice.
    """
    norm_area: SkillArea | None = normalize_skill_area(skill_area)
    lv = level.strip().lower()
    norm_level: SkillLevel | None = (
        lv if lv in ("beginner", "intermediate", "advanced") else None  # type: ignore[assignment]
    )
    m = mode.strip().lower()
    norm_mode = m if m in ("solo", "partner") else None
    avail_eq = (
        normalize_equipment_list(available_equipment_csv.split(","))
        if available_equipment_csv.strip()
        else None
    )
    unavail_eq = (
        normalize_equipment_list(unavailable_equipment_csv.split(","))
        if unavailable_equipment_csv.strip()
        else None
    )
    minutes_filter = available_minutes if available_minutes > 0 else None

    result = filter_drills(
        skill_area=norm_area,
        level=norm_level,
        mode=norm_mode,  # type: ignore[arg-type]
        available_minutes=minutes_filter,
        available_equipment=avail_eq,
        unavailable_equipment=unavail_eq,
    )
    eligible = result["eligible"]
    excluded = result["excluded"]

    feasibility_hint = ""
    if not eligible:
        if minutes_filter is not None and minutes_filter < MIN_FEASIBLE_SESSION_MINUTES:
            feasibility_hint = (
                f"{minutes_filter} minutes is too short for any valid drill "
                f"(minimum feasible session is {MIN_FEASIBLE_SESSION_MINUTES} minutes). "
                "Offer a 5-minute solo shadow drill if the player can add a couple minutes."
            )
        else:
            feasibility_hint = (
                "No catalog drills match all current constraints. Inspect excluded_drills "
                "to explain what blocks eligibility and suggest a feasible adjustment "
                "(for example: switching to a no-marker solo drill, adding time, or switching mode)."
            )

    return {
        "status": "success" if eligible else "no_eligible_drills",
        "eligible_count": len(eligible),
        "eligible_drills": [d.model_dump() for d in eligible],
        "excluded_drills": excluded,
        "feasibility_hint": feasibility_hint,
    }


def get_recent_results(
    skill_area: str,
    drill_id: str,
    limit: int,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Retrieve persisted practice history and comparable results from SQLite.

    Use this before planning a session to personalize drill selection based on
    actual recorded performance, or to detect an empty history and establish a
    baseline session. Results are grouped strictly by matching drill ID and
    scoring setup key so only comparable sessions are compared.

    Args:
        skill_area: Skill filter ('short_serve', 'footwork', or '' for all skills).
        drill_id: Optional exact drill ID filter (or '' for all drills).
        limit: Maximum number of recent results to return (pass 10 by default).

    Returns:
        Dictionary with history status, coaching signal ('baseline', 'simplify',
        'repeat', 'progress'), explanation, comparable groups, and recent results.
    """
    player_id = str(tool_context.state.get("player_id") or DEFAULT_PLAYER_ID)
    norm_area = normalize_skill_area(skill_area)
    resolved_drill_id = drill_id.strip() or None
    resolved_limit = max(1, min(int(limit) if limit > 0 else 10, 50))

    store = get_store()
    summary = store.get_progress_summary(
        player_id=player_id,
        skill_area=norm_area,
        drill_id=resolved_drill_id,
        limit=resolved_limit,
    )
    return {
        "status": "success",
        "player_id": summary.player_id,
        "skill_area": summary.skill_area,
        "has_history_for_skill": summary.has_history_for_skill,
        "coaching_signal": summary.coaching_signal,
        "coaching_explanation": summary.coaching_explanation,
        "recommended_drill_id": summary.recommended_drill_id,
        "comparable_groups": [g.model_dump() for g in summary.comparable_groups],
        "recent_results": [r.model_dump() for r in summary.recent_results],
    }


def propose_and_validate_plan(
    skill_goal: str,
    skill_area: str,
    level: str,
    mode: str,
    available_minutes: int,
    available_equipment_csv: str,
    unavailable_equipment_csv: str,
    blocks_json: str,
    personalization_basis: str,
    change_summary: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Validate and save a structured badminton practice plan in Python.

    Merges updated constraints onto existing session state (preserving untouched
    constraints during replanning), validates total duration (including warm-up
    and rest), equipment availability, and solo/partner rules, and persists the
    validated plan to session state and SQLite.

    Args:
        skill_goal: Natural-language skill objective (pass '' to keep existing).
        skill_area: 'short_serve', 'footwork', or '' to keep existing.
        level: 'beginner', 'intermediate', 'advanced', or '' to keep existing.
        mode: 'solo', 'partner', or '' to keep existing.
        available_minutes: Total time budget in minutes (pass 0 to keep existing).
        available_equipment_csv: Comma-separated available equipment (or '' to keep existing).
        unavailable_equipment_csv: Comma-separated unavailable equipment (or '' to keep existing).
        blocks_json: JSON array of plan blocks. Each object has keys: block_type
            ('warmup'|'drill'|'rest'|'cooldown'), title, drill_id (string or null),
            minutes (int), instructions (list of strings), target (string).
        personalization_basis: Short note explaining how history (or baseline) shaped the plan.
        change_summary: One-sentence explanation of the meaningful change when replanning (or '' for initial plan).

    Returns:
        Dictionary with status ('validated' or 'validation_failed'), validated plan or errors,
        merged constraints, and suggested adjustments if invalid.
    """
    existing_constraints = tool_context.state.get("session_constraints")
    merged = merge_constraints(
        existing_constraints,
        skill_goal=skill_goal,
        skill_area=skill_area,
        level=level,
        mode=mode,
        available_minutes=available_minutes,
        available_equipment_csv=available_equipment_csv,
        unavailable_equipment_csv=unavailable_equipment_csv,
    )
    tool_context.state["session_constraints"] = merged.model_dump()

    missing_required: list[str] = []
    if not merged.skill_area:
        missing_required.append("skill_area ('short_serve' or 'footwork')")
    if not merged.mode:
        missing_required.append("mode ('solo' or 'partner')")
    if not merged.available_minutes:
        missing_required.append("available_minutes")
    if missing_required:
        return {
            "status": "validation_failed",
            "errors": [
                f"Missing required constraints before validating plan: {', '.join(missing_required)}."
            ],
            "suggested_adjustments": [
                "Ask a focused follow-up question to capture the missing detail(s)."
            ],
            "merged_constraints": merged.model_dump(),
        }

    try:
        raw_blocks = json.loads(blocks_json)
    except json.JSONDecodeError as exc:
        return {
            "status": "validation_failed",
            "errors": [f"blocks_json is not valid JSON: {exc}"],
            "suggested_adjustments": ["Pass a valid JSON array of block objects."],
            "merged_constraints": merged.model_dump(),
        }

    if not isinstance(raw_blocks, list) or not raw_blocks:
        return {
            "status": "validation_failed",
            "errors": ["blocks_json must be a non-empty JSON list of blocks."],
            "suggested_adjustments": ["Include at least one eligible drill block."],
            "merged_constraints": merged.model_dump(),
        }

    catalog = load_catalog()
    parsed_blocks: list[PlanBlock] = []
    equipment_used: list[str] = []

    for idx, raw_item in enumerate(raw_blocks, start=1):
        if not isinstance(raw_item, dict):
            return {
                "status": "validation_failed",
                "errors": [f"Block {idx} must be a JSON object."],
                "suggested_adjustments": ["Format every block as an object."],
                "merged_constraints": merged.model_dump(),
            }
        block_type = str(raw_item.get("block_type") or "drill").strip().lower()
        drill_id_val = raw_item.get("drill_id")
        drill_id_str = str(drill_id_val).strip() if drill_id_val else None
        drill = (
            get_drill_by_id(drill_id_str, catalog=catalog)
            if (block_type == "drill" and drill_id_str)
            else None
        )

        raw_instructions = raw_item.get("instructions") or []
        if isinstance(raw_instructions, str):
            instructions = [raw_instructions.strip()] if raw_instructions.strip() else []
        else:
            instructions = [str(x).strip() for x in raw_instructions if str(x).strip()]
        if not instructions and drill is not None:
            instructions = list(drill.instructions)

        target_str = str(raw_item.get("target") or "").strip()
        if not target_str and drill is not None:
            target_str = drill.measurement.target_description

        title_str = str(raw_item.get("title") or "").strip()
        if not title_str and drill is not None:
            title_str = drill.name
        elif not title_str:
            title_str = block_type.title()

        try:
            minutes_int = int(raw_item.get("minutes", 0))
        except (TypeError, ValueError):
            minutes_int = 0

        if minutes_int <= 0:
            return {
                "status": "validation_failed",
                "errors": [
                    f"Block {idx} ('{title_str}') must specify a positive integer 'minutes'."
                ],
                "suggested_adjustments": ["Set minutes >= 1 for each block."],
                "merged_constraints": merged.model_dump(),
            }

        if drill is not None:
            for eq in drill.equipment_required:
                if eq not in equipment_used:
                    equipment_used.append(eq)

        parsed_blocks.append(
            PlanBlock(
                block_type=block_type,  # type: ignore[arg-type]
                title=title_str,
                drill_id=drill_id_str,
                minutes=minutes_int,
                instructions=instructions,
                target=target_str,
                scoring_setup_key=(
                    drill.measurement.scoring_setup_key if drill is not None else None
                ),
            )
        )

    total_minutes = sum(b.minutes for b in parsed_blocks)
    player_id = str(tool_context.state.get("player_id") or DEFAULT_PLAYER_ID)
    session_id = str(tool_context.session.id)
    resolved_level: SkillLevel = merged.level or "intermediate"
    resolved_goal = (
        merged.skill_goal
        or f"Improve {merged.skill_area.replace('_', ' ')}"
    )

    candidate_plan = PracticePlan(
        plan_id=f"PLAN-{uuid.uuid4().hex[:8].upper()}",
        session_id=session_id,
        player_id=player_id,
        created_at=datetime.datetime.now(datetime.UTC).isoformat(),
        skill_goal=resolved_goal,
        skill_area=merged.skill_area,
        level=resolved_level,
        mode=merged.mode,
        available_minutes=merged.available_minutes,
        total_minutes=total_minutes,
        blocks=parsed_blocks,
        equipment_used=equipment_used,
        personalization_basis=(
            personalization_basis.strip()
            or "Baseline session (no prior recorded results for this skill)."
        ),
        change_summary=change_summary.strip() or None,
        validated=False,
        validation_notes=[],
    )

    report = validate_plan(candidate_plan, merged, catalog=catalog)
    TRACE_RECORDER.record(
        "plan_validation",
        session_id=session_id,
        plan_id=candidate_plan.plan_id,
        is_valid=report.is_valid,
        total_minutes=report.computed_total_minutes,
        available_minutes=merged.available_minutes,
        mode=merged.mode,
        errors=report.errors,
    )

    if not report.is_valid:
        tool_context.state["last_validation_report"] = report.model_dump()
        return {
            "status": "validation_failed",
            "errors": report.errors,
            "warnings": report.warnings,
            "computed_total_minutes": report.computed_total_minutes,
            "suggested_adjustments": report.suggested_adjustments,
            "merged_constraints": merged.model_dump(),
        }

    candidate_plan.validated = True
    candidate_plan.validation_notes = [
        (
            f"Validated: {candidate_plan.total_minutes}/{candidate_plan.available_minutes} min "
            f"({candidate_plan.mode} mode), all drills eligible."
        ),
        *report.warnings,
    ]
    get_store().save_plan(candidate_plan)

    tool_context.state["active_plan"] = candidate_plan.model_dump()
    tool_context.state["last_validation_report"] = report.model_dump()
    if candidate_plan.change_summary:
        tool_context.state["last_change_summary"] = candidate_plan.change_summary

    return {
        "status": "validated",
        "plan": candidate_plan.model_dump(),
        "validation": report.model_dump(),
        "merged_constraints": merged.model_dump(),
    }


def draft_practice_result(
    raw_result_text: str,
    drill_id: str,
    successes: int,
    attempts: int,
    miss_pattern: str,
    notes: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Parse and validate a practice result for player confirmation before saving.

    Does NOT write to the database. Rejects invalid metrics (such as 21/20) and
    stores valid drafts in session state awaiting explicit player confirmation.

    Args:
        raw_result_text: Natural-language description (e.g. '7 of 20 serves landed in target. Most misses went long.').
        drill_id: Exact catalog drill ID (or '' to infer from active plan / text).
        successes: Number of successful reps (pass -1 if relying on raw_result_text parsing).
        attempts: Total attempts (pass 0 if relying on raw_result_text parsing).
        miss_pattern: Miss trend ('long', 'short', 'into_net', 'wide', 'high', 'none', or '' to infer).
        notes: Additional notes (or '' to use raw_result_text).

    Returns:
        Dictionary with parsed draft for confirmation or validation errors.
    """
    player_id = str(tool_context.state.get("player_id") or DEFAULT_PLAYER_ID)
    session_id = str(tool_context.session.id)
    active_plan = tool_context.state.get("active_plan") or {}
    resolved_drill_id = drill_id.strip() or None
    if resolved_drill_id is None and active_plan:
        for block in active_plan.get("blocks", []):
            if block.get("block_type") == "drill" and block.get("drill_id"):
                resolved_drill_id = str(block["drill_id"])
                break

    draft = parse_result_entry(
        raw_text=raw_result_text,
        drill_id=resolved_drill_id,
        successes=successes if successes >= 0 else None,
        attempts=attempts if attempts > 0 else None,
        miss_pattern=miss_pattern or None,
        notes=notes or None,
        player_id=player_id,
        session_id=session_id,
        plan_id=active_plan.get("plan_id") if isinstance(active_plan, dict) else None,
    )

    if not draft.is_valid:
        return {
            "status": "invalid_result",
            "validation_errors": draft.validation_errors,
            "draft": draft.model_dump(),
        }

    tool_context.state["pending_result_draft"] = draft.model_dump()
    return {
        "status": "awaiting_confirmation",
        "draft": draft.model_dump(),
        "confirmation_prompt": (
            f"Ready to save: {draft.drill_name} — {draft.successes}/{draft.attempts} "
            f"{draft.unit} ({round(draft.score_value * 100)}%), "
            f"miss pattern: {draft.miss_pattern}. Please confirm to save."
        ),
    }


def confirm_practice_result(
    confirm: bool,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Save or discard the pending validated result draft after player confirmation.

    Safe to retry: submitting the same confirmed result multiple times creates
    only one SQLite record via its deterministic idempotency key.

    Args:
        confirm: True when the player explicitly confirms saving the parsed draft; False to cancel.

    Returns:
        Dictionary with saved record details (and deduplicated flag) or cancellation notice.
    """
    raw_draft = tool_context.state.get("pending_result_draft")
    if not raw_draft:
        return {
            "status": "no_pending_draft",
            "message": "There is no pending practice result draft to confirm.",
        }

    if not confirm:
        tool_context.state["pending_result_draft"] = None
        return {
            "status": "cancelled",
            "message": "Pending practice result discarded without saving.",
        }

    draft = PracticeResultDraft.model_validate(raw_draft)
    try:
        record = get_store().save_confirmed_result(draft)
    except ValueError as exc:
        return {
            "status": "invalid_result",
            "validation_errors": [str(exc)],
        }

    tool_context.state["pending_result_draft"] = None
    TRACE_RECORDER.record(
        "result_persisted",
        session_id=str(tool_context.session.id),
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
