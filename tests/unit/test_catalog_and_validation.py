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

"""Deterministic unit tests for the drill catalog, eligibility, and plan validation."""

from __future__ import annotations

import datetime

from app.catalog import filter_drills, load_catalog
from app.memory import merge_constraints
from app.schemas import PlanBlock, PracticePlan, SessionConstraints
from app.tools import find_drills
from app.validation import validate_plan


def _make_plan(
    *,
    mode: str,
    available_minutes: int,
    blocks: list[PlanBlock],
    skill_area: str = "short_serve",
    level: str = "intermediate",
    change_summary: str | None = None,
) -> PracticePlan:
    return PracticePlan(
        plan_id="PLAN-TEST01",
        session_id="sess-test",
        player_id="default_player",
        created_at=datetime.datetime.now(datetime.UTC).isoformat(),
        skill_goal="Improve doubles backhand short serve",
        skill_area=skill_area,  # type: ignore[arg-type]
        level=level,  # type: ignore[arg-type]
        mode=mode,  # type: ignore[arg-type]
        available_minutes=available_minutes,
        total_minutes=sum(b.minutes for b in blocks),
        blocks=blocks,
        change_summary=change_summary,
    )


def test_curated_catalog_coverage_and_structure() -> None:
    """Catalog contains 8-12 drills covering short-serve & footwork, solo & partner."""
    catalog = load_catalog()
    assert 8 <= len(catalog) <= 12

    short_serve = [d for d in catalog if d.skill_area == "short_serve"]
    footwork = [d for d in catalog if d.skill_area == "footwork"]
    assert len(short_serve) >= 4
    assert len(footwork) >= 4
    assert any(not d.partner_required for d in short_serve)
    assert any(d.partner_required for d in short_serve)
    assert any(not d.partner_required for d in footwork)
    assert any(d.partner_required for d in footwork)

    for drill in catalog:
        assert drill.id
        assert drill.min_minutes <= drill.default_minutes <= drill.max_minutes
        assert drill.instructions
        assert drill.measurement.scoring_setup_key
        assert drill.measurement.target_description


def test_25m_partner_session_adapts_to_valid_15m_solo_session() -> None:
    """Scenario 1: 25-minute partner session becomes a valid 15-minute solo session."""
    # Turn 1: 25-minute partner doubles short serve session
    c1 = merge_constraints(
        None,
        skill_goal="Improve doubles backhand short serve",
        skill_area="short_serve",
        level="intermediate",
        mode="partner",
        available_minutes=25,
    )
    partner_plan = _make_plan(
        mode="partner",
        available_minutes=25,
        blocks=[
            PlanBlock(
                block_type="warmup",
                title="Dynamic shoulder & wrist warm-up",
                minutes=3,
                instructions=["Light shadow swings and wrist mobility."],
                target="Loosen grip tension before serving",
            ),
            PlanBlock(
                block_type="drill",
                title="Partner Doubles Backhand Short Serve Feedback Loop",
                drill_id="srv_partner_target_feed",
                minutes=10,
                instructions=["Serve 20 tight T-zone serves with partner calls."],
                target="13/20 tight serves called by partner",
            ),
            PlanBlock(
                block_type="rest",
                title="Shuttle collection & water break",
                minutes=2,
                instructions=["Collect shuttles and review depth feedback."],
                target="Reset grip posture",
            ),
            PlanBlock(
                block_type="drill",
                title="Partner Doubles Short Serve & Third-Shot Pressure",
                drill_id="srv_partner_doubles_pressure",
                minutes=10,
                instructions=["Mix T and wide serves under receiver pressure."],
                target="14/20 neutralized doubles serves",
            ),
        ],
    )
    r1 = validate_plan(partner_plan, c1)
    assert r1.is_valid, r1.errors
    assert r1.computed_total_minutes == 25

    # Follow-up 1: "My partner canceled" — preserves goal, level, and 25 min!
    c2 = merge_constraints(c1, mode="solo")
    assert c2.skill_goal == "Improve doubles backhand short serve"
    assert c2.skill_area == "short_serve"
    assert c2.level == "intermediate"
    assert c2.mode == "solo"
    assert c2.available_minutes == 25

    # Follow-up 2: "I only have 15 minutes now" — preserves goal, level, and solo mode!
    c3 = merge_constraints(c2, available_minutes=15)
    assert c3.skill_goal == "Improve doubles backhand short serve"
    assert c3.skill_area == "short_serve"
    assert c3.level == "intermediate"
    assert c3.mode == "solo"
    assert c3.available_minutes == 15

    # Old partner plan MUST fail validation under the new 15m solo constraints.
    stale_check = validate_plan(partner_plan, c3)
    assert not stale_check.is_valid
    assert any("requires a partner" in e for e in stale_check.errors)
    assert any("exceeds available budget" in e for e in stale_check.errors)

    # Re-run drill selection for 15m solo
    found = find_drills(
        skill_area=c3.skill_area or "",
        level=c3.level or "",
        mode=c3.mode or "",
        available_minutes=c3.available_minutes or 0,
        available_equipment_csv="",
        unavailable_equipment_csv="",
    )
    assert found["status"] == "success"
    assert all(not d["partner_required"] for d in found["eligible_drills"])

    # Valid adapted 15-minute solo plan (warm-up + solo drill + rest = 15m)
    solo_plan = _make_plan(
        mode="solo",
        available_minutes=15,
        change_summary=(
            "Switched from partner pressure drills to a 15-minute solo T-zone "
            "short-serve routine so you can still work on doubles backhand serves alone."
        ),
        blocks=[
            PlanBlock(
                block_type="warmup",
                title="Wrist mobility & shadow push warm-up",
                minutes=3,
                instructions=["Compact backhand serve shadow pushes."],
                target="Relaxed thumb grip",
            ),
            PlanBlock(
                block_type="drill",
                title="Solo Backhand Short Serve: Single T-Zone Target",
                drill_id="srv_solo_single_zone_t",
                minutes=10,
                instructions=["Serve 20 shuttles to one T-zone target marker."],
                target="Land at least 12/20 backhand short serves inside the T-zone target",
            ),
            PlanBlock(
                block_type="rest",
                title="Shuttle pickup & brief notes",
                minutes=2,
                instructions=["Collect shuttles and note miss trend (long/short/net)."],
                target="Log score accurately",
            ),
        ],
    )
    r3 = validate_plan(solo_plan, c3)
    assert r3.is_valid, r3.errors
    assert r3.computed_total_minutes == 15


def test_unavailable_equipment_excluded_and_rejected() -> None:
    """Scenario 2: A drill requiring unavailable equipment is excluded & rejected."""
    # Exclude target_marker (cones/towel) and string_or_tape
    res = filter_drills(
        skill_area="short_serve",
        mode="solo",
        unavailable_equipment=["cones", "string"],
    )
    eligible_ids = {d.id for d in res["eligible"]}
    assert "srv_solo_single_zone_t" not in eligible_ids
    assert "srv_solo_two_zone_t_wide" not in eligible_ids
    assert "srv_solo_height_tape" not in eligible_ids
    # No-marker drill remains eligible!
    assert "srv_solo_no_marker_line" in eligible_ids

    excluded_map = {e["drill_id"]: e["reasons"] for e in res["excluded"]}
    assert any("target_marker" in r for r in excluded_map["srv_solo_single_zone_t"])
    assert any("string_or_tape" in r for r in excluded_map["srv_solo_height_tape"])

    # Also verify plan validation rejects a drill requiring unavailable footwork_markers
    constraints = SessionConstraints(
        skill_goal="Footwork training",
        skill_area="footwork",
        level="intermediate",
        mode="solo",
        available_minutes=15,
        available_equipment=["racket"],
    )
    bad_plan = _make_plan(
        mode="solo",
        skill_area="footwork",
        available_minutes=15,
        blocks=[
            PlanBlock(
                block_type="drill",
                title="Solo 6-Corner Shadow Footwork Circuit",
                drill_id="fw_solo_six_corner_shadow",
                minutes=10,
                instructions=["Run 3 sets of 6 corners."],
                target="14/18 clean corner touches",
            )
        ],
    )
    report = validate_plan(bad_plan, constraints)
    assert not report.is_valid
    assert any("footwork_markers" in err for err in report.errors)


def test_warmup_and_rest_count_toward_time_limit() -> None:
    """Warm-up and rest minutes are counted in total_minutes and enforced strictly."""
    constraints = SessionConstraints(
        skill_goal="Short serve",
        skill_area="short_serve",
        level="beginner",
        mode="solo",
        available_minutes=10,
    )
    over_budget_plan = _make_plan(
        mode="solo",
        level="beginner",
        available_minutes=10,
        blocks=[
            PlanBlock(
                block_type="warmup",
                title="Warm-up",
                minutes=3,
                instructions=["Shoulder circles."],
                target="Warm shoulders",
            ),
            PlanBlock(
                block_type="drill",
                title="Solo Backhand Short Serve: Service-Line Depth Control",
                drill_id="srv_solo_no_marker_line",
                minutes=7,
                instructions=["Serve 20 shuttles."],
                target="12/20 serves in depth zone",
            ),
            PlanBlock(
                block_type="rest",
                title="Rest",
                minutes=2,
                instructions=["Hydrate."],
                target="Recover",
            ),
        ],
    )
    report = validate_plan(over_budget_plan, constraints)
    assert not report.is_valid
    assert report.computed_total_minutes == 12
    assert any("exceeds available budget" in e for e in report.errors)


def test_too_little_time_returns_no_eligible_drills_with_adjustment_hint() -> None:
    """When time is too short (< 5 min), find_drills reports no eligible drills + hint."""
    res = find_drills(
        skill_area="short_serve",
        level="intermediate",
        mode="solo",
        available_minutes=3,
        available_equipment_csv="",
        unavailable_equipment_csv="",
    )
    assert res["status"] == "no_eligible_drills"
    assert res["eligible_count"] == 0
    assert "5 minutes" in res["feasibility_hint"]
