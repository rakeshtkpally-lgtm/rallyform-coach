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

"""Deterministic Python validation for practice plans and logged results.

All eligibility rules, time-budget limits (including warm-up/rest), result bounds,
and idempotency fingerprints are strictly enforced here in application code — never
trusted to LLM judgment alone.
"""

from __future__ import annotations

import datetime
import hashlib
import re
import uuid

from app.catalog import (
    get_drill_by_id,
    load_catalog,
    normalize_equipment_list,
)
from app.pii import scrub_text
from app.schemas import (
    Drill,
    PlanValidationReport,
    PracticePlan,
    PracticeResultDraft,
    SessionConstraints,
)

MIN_FEASIBLE_SESSION_MINUTES = 5

_RATIO_PATTERNS = [
    re.compile(r"\b(-?\d+)\s*(?:of|out\s+of|/)\s*(-?\d+)\b", re.IGNORECASE),
    re.compile(r"\bmade\s+(-?\d+)\s*(?:from|in)\s*(-?\d+)\b", re.IGNORECASE),
]

_MISS_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("long", ("went long", "too long", "deep", "overshot", "past the line", "long")),
    ("short", ("went short", "too short", "fell short", "under the line", "short")),
    ("into_net", ("into the net", "hit the net", "net tape", "clipped the net", "in the net")),
    ("wide", ("went wide", "too wide", "outside", "wide")),
    ("high", ("too high", "floated", "popped up", "high")),
]


def validate_plan(
    plan: PracticePlan,
    constraints: SessionConstraints,
    catalog: list[Drill] | None = None,
) -> PlanValidationReport:
    """Validate duration, equipment, partner mode, and catalog integrity."""
    drills = catalog if catalog is not None else load_catalog()
    errors: list[str] = []
    warnings: list[str] = []
    suggestions: list[str] = []

    budget = constraints.available_minutes or plan.available_minutes
    if budget < MIN_FEASIBLE_SESSION_MINUTES:
        errors.append(
            f"Available time ({budget} min) is below the minimum feasible session "
            f"length ({MIN_FEASIBLE_SESSION_MINUTES} min)."
        )
        suggestions.append(
            f"Increase available time to at least {MIN_FEASIBLE_SESSION_MINUTES} minutes "
            "or run a single 5-minute solo shadow drill."
        )

    if not plan.blocks:
        errors.append("Practice plan must include at least one scheduled block.")
        return PlanValidationReport(
            is_valid=False,
            errors=errors,
            warnings=warnings,
            computed_total_minutes=0,
            suggested_adjustments=suggestions
            or ["Add at least one eligible drill block within your time budget."],
        )

    computed_total = 0
    drill_blocks = 0
    avail_eq = (
        set(normalize_equipment_list(constraints.available_equipment))
        if constraints.available_equipment is not None
        else None
    )
    unavail_eq = set(normalize_equipment_list(constraints.unavailable_equipment))

    expected_mode = constraints.mode or plan.mode
    if plan.mode != expected_mode:
        errors.append(
            f"Plan mode '{plan.mode}' does not match current constraint '{expected_mode}'."
        )

    for idx, block in enumerate(plan.blocks, start=1):
        if block.minutes <= 0:
            errors.append(f"Block {idx} ('{block.title}') must have positive minutes.")
            continue
        computed_total += block.minutes

        if block.block_type == "drill":
            drill_blocks += 1
            if not block.drill_id:
                errors.append(
                    f"Drill block {idx} ('{block.title}') is missing a catalog drill_id."
                )
                continue
            drill = get_drill_by_id(block.drill_id, catalog=drills)
            if drill is None:
                errors.append(
                    f"Drill '{block.drill_id}' does not exist in the curated catalog."
                )
                continue

            if expected_mode == "solo" and drill.partner_required:
                errors.append(
                    f"Drill '{drill.name}' ({drill.id}) requires a partner and is "
                    "not eligible for solo practice."
                )
                suggestions.append(
                    "Replace partner-only drills with a solo drill for the same skill."
                )
            elif expected_mode not in drill.supported_modes:
                errors.append(
                    f"Drill '{drill.name}' ({drill.id}) does not support '{expected_mode}' mode."
                )

            missing_eq: list[str] = []
            for eq in drill.equipment_required:
                if eq in unavail_eq or (avail_eq is not None and eq not in avail_eq):
                    missing_eq.append(eq)
            if missing_eq:
                errors.append(
                    f"Drill '{drill.name}' ({drill.id}) requires unavailable equipment: "
                    f"{', '.join(sorted(missing_eq))}."
                )
                suggestions.append(
                    "Swap to a drill that does not require "
                    f"{', '.join(sorted(missing_eq))}."
                )

            if constraints.level and constraints.level not in drill.levels:
                warnings.append(
                    f"Drill '{drill.name}' targets levels {drill.levels} "
                    f"(player level is '{constraints.level}')."
                )

            if block.minutes < drill.min_minutes:
                errors.append(
                    f"Drill '{drill.name}' is scheduled for {block.minutes} min, "
                    f"below its minimum of {drill.min_minutes} min."
                )
                suggestions.append(
                    f"Allocate at least {drill.min_minutes} min to '{drill.name}' "
                    "or choose a shorter drill."
                )
            elif block.minutes > drill.max_minutes:
                errors.append(
                    f"Drill '{drill.name}' is scheduled for {block.minutes} min, "
                    f"above its maximum of {drill.max_minutes} min."
                )

            if not block.instructions:
                errors.append(
                    f"Drill '{drill.name}' must include actionable instructions."
                )
            if not block.target.strip():
                errors.append(
                    f"Drill '{drill.name}' must include a measurable performance target."
                )

    if drill_blocks == 0:
        errors.append("Practice plan must include at least one valid drill block.")

    if computed_total > budget:
        errors.append(
            f"Total scheduled time ({computed_total} min, including warm-up/rest) "
            f"exceeds available budget ({budget} min)."
        )
        suggestions.append(
            f"Trim warm-up/rest or select fewer drills so total minutes <= {budget}."
        )

    if plan.total_minutes != computed_total:
        errors.append(
            f"Reported total_minutes ({plan.total_minutes}) does not match the sum of "
            f"scheduled blocks ({computed_total} min)."
        )

    # Deduplicate suggestions while preserving order.
    dedup_suggestions = list(dict.fromkeys(suggestions))

    return PlanValidationReport(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        computed_total_minutes=computed_total,
        suggested_adjustments=dedup_suggestions,
    )


def detect_miss_pattern(text: str) -> str:
    """Extract a normalized miss pattern from natural-language notes."""
    lower = text.strip().lower()
    if not lower:
        return "none"
    for label, keywords in _MISS_KEYWORDS:
        if any(kw in lower for kw in keywords):
            return label
    return "none"


def validate_result_metrics(
    *,
    drill: Drill | None,
    successes: int | None,
    attempts: int | None,
    score_value: float | None = None,
) -> tuple[bool, list[str], float]:
    """Validate drill-specific numeric metrics before confirmation or DB write.

    Explicitly rejects invalid scores such as 21 successes out of 20 attempts,
    negative counts, or zero attempts.
    """
    errors: list[str] = []

    if drill is None:
        errors.append("Unknown drill_id: select a valid drill from the catalog.")
        return False, errors, 0.0

    metric_type = drill.measurement.metric_type
    if metric_type in ("accuracy_ratio", "clean_reps_ratio"):
        if successes is None or attempts is None:
            errors.append(
                f"Drill '{drill.name}' requires both successes and attempts "
                "(for example: '7 of 20')."
            )
            return False, errors, 0.0
        if isinstance(successes, bool) or isinstance(attempts, bool):
            errors.append("Successes and attempts must be integers, not booleans.")
            return False, errors, 0.0
        if attempts <= 0:
            errors.append(f"Attempts must be greater than 0 (got {attempts}).")
        if successes < 0:
            errors.append(f"Successes cannot be negative (got {successes}).")
        if attempts > 0 and successes > attempts:
            errors.append(
                f"Invalid score: successes ({successes}) cannot exceed attempts ({attempts})."
            )
        if attempts > 500:
            errors.append(
                f"Attempts ({attempts}) is unrealistically large for one drill log (max 500)."
            )
        if errors:
            return False, errors, 0.0
        return True, [], round(successes / attempts, 4)

    # Timed reps metric fallback
    val = score_value if score_value is not None else (float(successes) if successes is not None else None)
    if val is None or val < 0:
        errors.append("Score value must be a non-negative number.")
        return False, errors, 0.0
    return True, [], round(float(val), 4)


def compute_idempotency_key(
    *,
    player_id: str,
    session_id: str,
    drill_id: str,
    scoring_setup_key: str,
    successes: int | None,
    attempts: int | None,
    score_value: float,
    miss_pattern: str,
    notes: str,
    practiced_at: str,
) -> str:
    """Generate a deterministic fingerprint so duplicate confirmed submits stay idempotent."""
    canonical = "|".join(
        [
            player_id.strip().lower(),
            session_id.strip().lower(),
            drill_id.strip().lower(),
            scoring_setup_key.strip().lower(),
            "" if successes is None else str(successes),
            "" if attempts is None else str(attempts),
            f"{score_value:.4f}",
            miss_pattern.strip().lower(),
            " ".join(notes.strip().lower().split()),
            practiced_at[:10],
        ]
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def parse_result_entry(
    *,
    raw_text: str = "",
    drill_id: str | None = None,
    successes: int | None = None,
    attempts: int | None = None,
    miss_pattern: str | None = None,
    notes: str | None = None,
    player_id: str = "default_player",
    session_id: str = "default_session",
    plan_id: str | None = None,
    practiced_at: str | None = None,
    catalog: list[Drill] | None = None,
) -> PracticeResultDraft:
    """Parse natural-language or form inputs into a validated, unconfirmed draft.

    Never writes to SQLite — returns a ``PracticeResultDraft`` for user confirmation.
    """
    drills = catalog if catalog is not None else load_catalog()

    parsed_successes = successes
    parsed_attempts = attempts

    if (parsed_successes is None or parsed_attempts is None) and raw_text:
        for pattern in _RATIO_PATTERNS:
            match = pattern.search(raw_text)
            if match:
                parsed_successes = int(match.group(1))
                parsed_attempts = int(match.group(2))
                break

    # Resolve drill either by explicit drill_id or best-effort natural-language hint.
    drill = get_drill_by_id(drill_id, catalog=drills) if drill_id else None
    if drill is None and raw_text:
        lower = raw_text.lower()
        if "serve" in lower:
            if "two" in lower or "wide" in lower:
                drill = get_drill_by_id("srv_solo_two_zone_t_wide", catalog=drills)
            elif "partner" in lower and "pressure" in lower:
                drill = get_drill_by_id("srv_partner_doubles_pressure", catalog=drills)
            elif "partner" in lower:
                drill = get_drill_by_id("srv_partner_target_feed", catalog=drills)
            else:
                drill = get_drill_by_id("srv_solo_single_zone_t", catalog=drills)
        elif any(k in lower for k in ("footwork", "lunge", "corner", "chasse", "chassé")):
            if "6" in lower or "six" in lower:
                drill = get_drill_by_id("fw_solo_six_corner_shadow", catalog=drills)
            elif "transfer" in lower or "pickup" in lower:
                drill = get_drill_by_id("fw_solo_shuttle_transfer", catalog=drills)
            else:
                drill = get_drill_by_id("fw_solo_split_step_front", catalog=drills)

    resolved_notes_raw = (notes if notes is not None else raw_text).strip()
    resolved_notes, _ = scrub_text(resolved_notes_raw)
    scrubbed_raw_input, _ = scrub_text(raw_text.strip())
    resolved_miss = (
        miss_pattern.strip().lower()
        if miss_pattern and miss_pattern.strip()
        else detect_miss_pattern(resolved_notes or scrubbed_raw_input)
    )
    resolved_date = practiced_at or datetime.datetime.now(datetime.UTC).isoformat()

    is_valid, errors, score_value = validate_result_metrics(
        drill=drill,
        successes=parsed_successes,
        attempts=parsed_attempts,
    )

    resolved_drill_id = drill.id if drill else (drill_id or "unknown_drill")
    resolved_drill_name = drill.name if drill else "Unknown Drill"
    resolved_skill = drill.skill_area if drill else "short_serve"
    resolved_setup_key = (
        drill.measurement.scoring_setup_key if drill else "unknown_setup"
    )
    resolved_metric_type = (
        drill.measurement.metric_type if drill else "accuracy_ratio"
    )
    resolved_unit = drill.measurement.unit if drill else "reps"

    idem_key = compute_idempotency_key(
        player_id=player_id,
        session_id=session_id,
        drill_id=resolved_drill_id,
        scoring_setup_key=resolved_setup_key,
        successes=parsed_successes,
        attempts=parsed_attempts,
        score_value=score_value,
        miss_pattern=resolved_miss,
        notes=resolved_notes,
        practiced_at=resolved_date,
    )

    return PracticeResultDraft(
        draft_id=f"DRAFT-{uuid.uuid4().hex[:8].upper()}",
        player_id=player_id,
        session_id=session_id,
        plan_id=plan_id,
        drill_id=resolved_drill_id,
        drill_name=resolved_drill_name,
        skill_area=resolved_skill,
        scoring_setup_key=resolved_setup_key,
        metric_type=resolved_metric_type,
        successes=parsed_successes,
        attempts=parsed_attempts,
        score_value=score_value,
        unit=resolved_unit,
        miss_pattern=resolved_miss,
        notes=resolved_notes,
        raw_input=scrubbed_raw_input,
        practiced_at=resolved_date,
        idempotency_key=idem_key,
        is_valid=is_valid,
        validation_errors=errors,
    )


def summarize_miss_adjustment(drill: Drill, miss_pattern: str, score_rate: float) -> str:
    """Produce a concise domain-grounded personalization cue from a recorded result."""
    if score_rate < drill.measurement.simplify_below_rate:
        if drill.skill_area == "short_serve":
            if miss_pattern == "long":
                return (
                    "Accuracy is below 50% and most misses went long — keep the serve-placement "
                    "goal, simplify to one T-zone target, shorten the backswing, and focus on "
                    "softer depth control."
                )
            if miss_pattern == "into_net":
                return (
                    "Accuracy is below 50% with misses into the net — keep the serve-placement "
                    "goal, use one target zone, and elevate shuttle contact slightly below waist "
                    "with a smooth forward push."
                )
            return (
                "Accuracy is below 50% — keep the serve-placement goal and simplify to one "
                "target zone to rebuild consistent contact."
            )
        return (
            f"Clean execution is below {int(drill.measurement.simplify_below_rate * 100)}% — "
            "simplify footwork complexity and prioritize crisp split-step balance before adding speed."
        )

    if score_rate >= drill.measurement.progress_at_or_above_rate:
        return (
            f"Target met ({int(score_rate * 100)}%) — ready to progress difficulty or add "
            "a second target zone / reaction pressure."
        )

    return (
        f"Solid progress ({int(score_rate * 100)}%) — repeat the same drill setup once more "
        "to lock in consistency before progressing."
    )
