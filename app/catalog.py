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

"""Curated JSON drill catalog loader and deterministic eligibility filtering."""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

from app.schemas import Drill, PracticeMode, SkillArea, SkillLevel

DEFAULT_CATALOG_PATH = Path(__file__).resolve().parent / "data" / "drills.json"

# Maps common recreational player wording to canonical equipment keys in drills.json.
EQUIPMENT_ALIASES: dict[str, str] = {
    "racket": "racket",
    "racquet": "racket",
    "badminton racket": "racket",
    "shuttle": "shuttlecocks",
    "shuttles": "shuttlecocks",
    "shuttlecock": "shuttlecocks",
    "shuttlecocks": "shuttlecocks",
    "birdie": "shuttlecocks",
    "birdies": "shuttlecocks",
    "tube of shuttles": "shuttlecocks",
    "net": "court_net",
    "court": "court_net",
    "court_net": "court_net",
    "court and net": "court_net",
    "badminton net": "court_net",
    "cone": "target_marker",
    "cones": "target_marker",
    "towel": "target_marker",
    "target": "target_marker",
    "target_marker": "target_marker",
    "target marker": "target_marker",
    "target markers": "target_marker",
    "target mat": "target_marker",
    "hoop": "target_marker",
    "hula hoop": "target_marker",
    "string": "string_or_tape",
    "tape": "string_or_tape",
    "height tape": "string_or_tape",
    "height string": "string_or_tape",
    "string_or_tape": "string_or_tape",
    "footwork marker": "footwork_markers",
    "footwork markers": "footwork_markers",
    "footwork_markers": "footwork_markers",
    "floor markers": "footwork_markers",
    "spot markers": "footwork_markers",
    "markers": "footwork_markers",
}


def normalize_equipment_item(item: str) -> str:
    """Normalize a single equipment string to its canonical catalog key."""
    cleaned = item.strip().lower().replace("-", " ")
    cleaned = " ".join(cleaned.split())
    return EQUIPMENT_ALIASES.get(cleaned, cleaned.replace(" ", "_"))


def normalize_equipment_list(items: list[str] | None) -> list[str]:
    """Normalize and deduplicate a list of equipment items while preserving order."""
    if not items:
        return []
    seen: set[str] = set()
    normalized: list[str] = []
    for raw in items:
        if not raw or not raw.strip():
            continue
        key = normalize_equipment_item(raw)
        if key not in seen:
            seen.add(key)
            normalized.append(key)
    return normalized


def normalize_skill_area(raw: str | None) -> SkillArea | None:
    """Map free-text skill goals to a supported catalog SkillArea."""
    if not raw:
        return None
    text = raw.strip().lower()
    if any(k in text for k in ("serve", "service", "short_serve", "backhand serve")):
        return "short_serve"
    if any(
        k in text
        for k in ("footwork", "lunge", "chasse", "chassé", "split", "corner", "shadow")
    ):
        return "footwork"
    return None


@functools.lru_cache(maxsize=4)
def load_catalog(catalog_path: str | Path | None = None) -> list[Drill]:
    """Load and validate the curated JSON drill catalog."""
    path = Path(catalog_path) if catalog_path else DEFAULT_CATALOG_PATH
    raw_items = json.loads(path.read_text(encoding="utf-8"))
    return [Drill.model_validate(item) for item in raw_items]


def get_drill_by_id(
    drill_id: str, catalog: list[Drill] | None = None
) -> Drill | None:
    """Look up a single drill by its exact ID."""
    drills = catalog if catalog is not None else load_catalog()
    for drill in drills:
        if drill.id == drill_id:
            return drill
    return None


def filter_drills(
    *,
    skill_area: SkillArea | None = None,
    level: SkillLevel | None = None,
    mode: PracticeMode | None = None,
    available_minutes: int | None = None,
    available_equipment: list[str] | None = None,
    unavailable_equipment: list[str] | None = None,
    catalog: list[Drill] | None = None,
) -> dict[str, Any]:
    """Deterministically filter drills by eligibility and record exclusion reasons.

    Returns a dictionary containing:
    - ``eligible``: list of eligible ``Drill`` objects (sorted by difficulty rank).
    - ``excluded``: list of ``{"drill_id", "name", "reasons"}`` dicts for transparency.
    """
    drills = catalog if catalog is not None else load_catalog()
    avail_set = (
        set(normalize_equipment_list(available_equipment))
        if available_equipment is not None
        else None
    )
    unavail_set = set(normalize_equipment_list(unavailable_equipment))

    eligible: list[Drill] = []
    excluded: list[dict[str, Any]] = []

    for drill in drills:
        reasons: list[str] = []

        if skill_area and drill.skill_area != skill_area:
            reasons.append(f"skill area is '{drill.skill_area}', requested '{skill_area}'")

        if level and level not in drill.levels:
            reasons.append(
                f"targets levels {drill.levels}, player level is '{level}'"
            )

        if mode:
            if mode == "solo" and drill.partner_required:
                reasons.append("requires a practice partner (unavailable in solo mode)")
            elif mode not in drill.supported_modes:
                reasons.append(
                    f"supports modes {drill.supported_modes}, requested '{mode}'"
                )

        if available_minutes is not None and drill.min_minutes > available_minutes:
            reasons.append(
                f"minimum duration ({drill.min_minutes} min) exceeds available time "
                f"({available_minutes} min)"
            )

        missing_required: list[str] = []
        for eq in drill.equipment_required:
            if eq in unavail_set:
                missing_required.append(eq)
            elif avail_set is not None and eq not in avail_set:
                missing_required.append(eq)
        if missing_required:
            reasons.append(
                f"requires unavailable equipment: {', '.join(sorted(missing_required))}"
            )

        if reasons:
            excluded.append(
                {
                    "drill_id": drill.id,
                    "name": drill.name,
                    "skill_area": drill.skill_area,
                    "reasons": reasons,
                }
            )
        else:
            eligible.append(drill)

    eligible.sort(key=lambda d: (d.difficulty_rank, d.min_minutes, d.id))
    return {"eligible": eligible, "excluded": excluded}
