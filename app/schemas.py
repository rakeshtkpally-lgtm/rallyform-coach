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

"""Pydantic data models shared across catalog, validation, storage, tools, and API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

SkillArea = Literal["short_serve", "footwork"]
SkillLevel = Literal["beginner", "intermediate", "advanced"]
PracticeMode = Literal["solo", "partner"]
BlockType = Literal["warmup", "drill", "rest", "cooldown"]
MetricType = Literal["accuracy_ratio", "clean_reps_ratio", "timed_reps"]
CoachingSignal = Literal["baseline", "simplify", "repeat", "progress"]


class DrillMeasurement(BaseModel):
    """Defines how performance is measured and compared for a drill."""

    metric_type: MetricType = Field(description="Type of measurable outcome.")
    scoring_setup_key: str = Field(
        description=(
            "Stable key identifying drill + scoring setup so progress comparisons "
            "only group truly comparable sessions."
        )
    )
    unit: str = Field(description="Display unit, e.g. 'serves in target' or 'clean reps'.")
    target_description: str = Field(
        description="Human-readable measurable target for a recreational player."
    )
    default_attempts: int = Field(
        gt=0, description="Standard attempt count for comparable tracking."
    )
    simplify_below_rate: float = Field(
        default=0.50,
        ge=0.0,
        le=1.0,
        description="Accuracy ratio below which the coach simplifies the drill setup.",
    )
    progress_at_or_above_rate: float = Field(
        default=0.70,
        ge=0.0,
        le=1.0,
        description="Accuracy ratio at/above which the coach progresses difficulty.",
    )


class Drill(BaseModel):
    """Curated badminton practice drill entry from drills.json."""

    id: str = Field(description="Unique drill identifier.")
    name: str = Field(description="Human-readable drill name.")
    skill_area: SkillArea = Field(description="Primary skill category.")
    levels: list[SkillLevel] = Field(description="Supported player levels.")
    partner_required: bool = Field(
        description="True when a practice partner is required to run this drill."
    )
    supported_modes: list[PracticeMode] = Field(
        description="Modes in which the drill is valid ('solo' and/or 'partner')."
    )
    equipment_required: list[str] = Field(
        default_factory=list,
        description="Canonical equipment keys required to run the drill.",
    )
    min_minutes: int = Field(gt=0, description="Minimum valid duration in minutes.")
    max_minutes: int = Field(gt=0, description="Maximum valid duration in minutes.")
    default_minutes: int = Field(gt=0, description="Recommended duration in minutes.")
    difficulty_rank: int = Field(
        ge=1, le=5, description="Relative difficulty from 1 (easiest) to 5 (hardest)."
    )
    target_zones: int = Field(
        default=1, ge=1, description="Number of target zones used in the drill setup."
    )
    simplify_to_drill_id: str | None = Field(
        default=None, description="Optional simpler drill ID when accuracy is low."
    )
    progress_to_drill_id: str | None = Field(
        default=None, description="Optional harder drill ID when target is met."
    )
    instructions: list[str] = Field(description="Step-by-step execution instructions.")
    coaching_cues: list[str] = Field(
        default_factory=list, description="Short mechanical cues for the player."
    )
    measurement: DrillMeasurement = Field(
        description="Performance measurement and comparability specification."
    )


class SessionConstraints(BaseModel):
    """Player constraints retained across conversation turns for safe replanning."""

    skill_goal: str | None = Field(
        default=None,
        description="Player's natural-language skill objective.",
    )
    skill_area: SkillArea | None = Field(
        default=None, description="Normalized skill area ('short_serve' or 'footwork')."
    )
    level: SkillLevel | None = Field(
        default=None, description="Player level ('beginner', 'intermediate', 'advanced')."
    )
    available_minutes: int | None = Field(
        default=None, description="Total practice budget in minutes."
    )
    mode: PracticeMode | None = Field(
        default=None, description="Practice mode ('solo' or 'partner')."
    )
    available_equipment: list[str] | None = Field(
        default=None,
        description=(
            "Explicit list of equipment available to the player. When None, "
            "standard court gear is assumed unless listed in unavailable_equipment."
        ),
    )
    unavailable_equipment: list[str] = Field(
        default_factory=list,
        description="Equipment explicitly unavailable to the player.",
    )
    focus_notes: str = Field(
        default="",
        description="Extra context (e.g. doubles backhand serve, miss pattern).",
    )


class PlanBlock(BaseModel):
    """One timed segment in a structured practice session plan."""

    block_type: BlockType = Field(description="Segment category.")
    title: str = Field(description="Readable segment or drill title.")
    drill_id: str | None = Field(
        default=None, description="Catalog drill ID when block_type == 'drill'."
    )
    minutes: int = Field(gt=0, description="Allocated duration in minutes.")
    instructions: list[str] = Field(
        default_factory=list, description="Actionable instructions for this block."
    )
    target: str = Field(
        default="", description="Measurable target or focus cue for this block."
    )
    scoring_setup_key: str | None = Field(
        default=None,
        description="Comparability key copied from the catalog drill when applicable.",
    )


class PracticePlan(BaseModel):
    """Validated structured practice session plan."""

    plan_id: str = Field(description="Unique identifier for this plan revision.")
    session_id: str = Field(description="Conversation session ID.")
    player_id: str = Field(default="default_player", description="Player identifier.")
    created_at: str = Field(description="ISO-8601 UTC timestamp.")
    skill_goal: str = Field(description="Preserved practice objective.")
    skill_area: SkillArea = Field(description="Primary skill area.")
    level: SkillLevel = Field(description="Target player level.")
    mode: PracticeMode = Field(description="Solo or partner mode.")
    available_minutes: int = Field(gt=0, description="Player's time budget.")
    total_minutes: int = Field(
        gt=0, description="Total scheduled minutes (warm-up + drills + rest + cooldown)."
    )
    blocks: list[PlanBlock] = Field(description="Ordered sequence of timed blocks.")
    equipment_used: list[str] = Field(
        default_factory=list, description="Union of equipment required by drills."
    )
    personalization_basis: str = Field(
        default="Baseline session (no prior comparable history for this skill).",
        description="How history (or lack of history) shaped this plan.",
    )
    change_summary: str | None = Field(
        default=None,
        description="One-sentence summary when adapting an existing plan.",
    )
    validated: bool = Field(
        default=False, description="True only after deterministic Python validation."
    )
    validation_notes: list[str] = Field(
        default_factory=list, description="Validation confirmation notes or warnings."
    )


class PlanValidationReport(BaseModel):
    """Deterministic Python validation outcome for a proposed plan."""

    is_valid: bool = Field(description="Whether the plan satisfies all hard rules.")
    errors: list[str] = Field(
        default_factory=list, description="Blocking rule violations."
    )
    warnings: list[str] = Field(
        default_factory=list, description="Non-blocking coaching advisories."
    )
    computed_total_minutes: int = Field(
        default=0, description="Authoritative sum of all scheduled block minutes."
    )
    suggested_adjustments: list[str] = Field(
        default_factory=list,
        description="Feasible adjustments when no valid plan can satisfy constraints.",
    )


class PracticeResultDraft(BaseModel):
    """Parsed & validated drill result awaiting user confirmation before DB write."""

    draft_id: str = Field(description="Temporary identifier for this unconfirmed draft.")
    player_id: str = Field(default="default_player")
    session_id: str = Field(default="default_session")
    plan_id: str | None = Field(default=None)
    drill_id: str = Field(description="Catalog drill ID.")
    drill_name: str = Field(description="Human-readable drill name.")
    skill_area: SkillArea = Field(description="Skill area of the drill.")
    scoring_setup_key: str = Field(
        description="Comparability key (drill + scoring setup)."
    )
    metric_type: MetricType = Field(description="Measurement type.")
    successes: int | None = Field(default=None)
    attempts: int | None = Field(default=None)
    score_value: float = Field(
        description="Normalized numeric score (0.0-1.0 for ratio metrics, or rep count)."
    )
    unit: str = Field(description="Measurement unit.")
    miss_pattern: str = Field(
        default="none",
        description="Detected or entered miss trend (e.g., 'long', 'short', 'into_net', 'wide', 'none').",
    )
    notes: str = Field(default="", description="Player notes about execution.")
    raw_input: str = Field(default="", description="Original natural-language entry.")
    practiced_at: str = Field(description="ISO-8601 date or timestamp of the practice.")
    idempotency_key: str = Field(
        description="Deterministic hash preventing duplicate records on retry."
    )
    is_valid: bool = Field(description="True if metric validation passed.")
    validation_errors: list[str] = Field(default_factory=list)


class PracticeResultRecord(PracticeResultDraft):
    """Confirmed, persisted drill result record in SQLite."""

    record_id: str = Field(description="Database primary key.")
    created_at: str = Field(description="ISO-8601 UTC timestamp when saved.")
    deduplicated: bool = Field(
        default=False,
        description="True when a retry matched an existing confirmed record.",
    )


class ComparableResultGroup(BaseModel):
    """A comparable series of results sharing the exact same drill and scoring setup."""

    drill_id: str
    drill_name: str
    skill_area: SkillArea
    scoring_setup_key: str
    unit: str
    target_description: str
    record_count: int
    latest_score_display: str
    best_score_display: str
    trend: Literal["baseline", "improving", "steady", "declining"]
    records: list[PracticeResultRecord]


class ProgressSummary(BaseModel):
    """Aggregated history and personalization guidance returned by storage/API."""

    player_id: str
    skill_area: SkillArea | None = None
    has_history_for_skill: bool = False
    coaching_signal: CoachingSignal = "baseline"
    coaching_explanation: str = ""
    recommended_drill_id: str | None = None
    recent_results: list[PracticeResultRecord] = Field(default_factory=list)
    comparable_groups: list[ComparableResultGroup] = Field(default_factory=list)
    recent_plans: list[dict[str, Any]] = Field(default_factory=list)
