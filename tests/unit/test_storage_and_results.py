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

"""Deterministic unit tests for result parsing, validation, idempotency, and SQLite persistence."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.storage import PracticeStore
from app.validation import parse_result_entry


def test_invalid_score_21_of_20_rejected_at_parse_and_storage(tmp_path: Path) -> None:
    """Scenario 3a: An invalid score (21/20) is rejected before DB write."""
    store = PracticeStore(tmp_path / "test.db")
    bad_draft = parse_result_entry(
        raw_text="21 of 20 serves landed in the target.",
        drill_id="srv_solo_single_zone_t",
    )
    assert not bad_draft.is_valid
    assert any("cannot exceed attempts" in e for e in bad_draft.validation_errors)

    with pytest.raises(ValueError, match="cannot exceed attempts"):
        store.save_confirmed_result(bad_draft)

    assert store.list_results() == []


def test_duplicate_confirmed_submission_creates_one_record(tmp_path: Path) -> None:
    """Scenario 3b: Submitting the same confirmed score twice creates one record."""
    store = PracticeStore(tmp_path / "test.db")
    draft = parse_result_entry(
        raw_text="7 of 20 serves landed in the target. Most misses went long.",
        drill_id="srv_solo_single_zone_t",
        practiced_at="2026-12-01T18:00:00+00:00",
    )
    assert draft.is_valid
    assert draft.successes == 7
    assert draft.attempts == 20
    assert draft.miss_pattern == "long"

    first = store.save_confirmed_result(draft)
    second = store.save_confirmed_result(draft)

    assert not first.deduplicated
    assert second.deduplicated
    assert first.record_id == second.record_id
    assert len(store.list_results()) == 1


def test_restart_persistence_retrieves_7_of_20_and_simplifies_next_session(
    tmp_path: Path,
) -> None:
    """Scenario 4: After app restart (new store instance), 7/20 drives simplification."""
    db_file = tmp_path / "rallyform.db"

    # Session 1: Save confirmed 7/20 long-miss short-serve result
    store_before_restart = PracticeStore(db_file)
    draft = parse_result_entry(
        raw_text="7 of 20 serves landed in the target. Most misses went long.",
        drill_id="srv_solo_two_zone_t_wide",
        practiced_at="2026-12-01T18:00:00+00:00",
    )
    assert draft.is_valid
    saved = store_before_restart.save_confirmed_result(draft)
    assert saved.successes == 7 and saved.attempts == 20

    # Simulate process restart: brand-new PracticeStore pointed at same SQLite DB
    store_after_restart = PracticeStore(db_file)
    progress = store_after_restart.get_progress_summary(skill_area="short_serve")

    assert progress.has_history_for_skill is True
    assert progress.coaching_signal == "simplify"
    assert progress.recommended_drill_id == "srv_solo_single_zone_t"
    assert "7/20" in progress.coaching_explanation
    assert "long" in progress.coaching_explanation.lower()
    assert "one t-zone target" in progress.coaching_explanation.lower()


def test_empty_history_offers_baseline_session(tmp_path: Path) -> None:
    """Scenario 5: With an empty history, progress signals a baseline session."""
    store = PracticeStore(tmp_path / "empty.db")
    progress = store.get_progress_summary(skill_area="short_serve")

    assert progress.has_history_for_skill is False
    assert progress.coaching_signal == "baseline"
    assert "baseline" in progress.coaching_explanation.lower()
    assert progress.comparable_groups == []


def test_progress_only_compares_matching_drill_and_scoring_setup(
    tmp_path: Path,
) -> None:
    """Different drills / scoring setups stay in separate comparable groups."""
    store = PracticeStore(tmp_path / "compare.db")

    d1 = parse_result_entry(
        raw_text="7 of 20 serves landed in the target. Most misses went long.",
        drill_id="srv_solo_single_zone_t",
        practiced_at="2026-11-29T12:00:00+00:00",
    )
    d2 = parse_result_entry(
        raw_text="13 of 20 serves landed in the target.",
        drill_id="srv_solo_single_zone_t",
        practiced_at="2026-12-01T12:00:00+00:00",
    )
    d3 = parse_result_entry(
        raw_text="11 of 20 alternating serves landed.",
        drill_id="srv_solo_two_zone_t_wide",
        practiced_at="2026-12-01T14:00:00+00:00",
    )
    store.save_confirmed_result(d1)
    store.save_confirmed_result(d2)
    store.save_confirmed_result(d3)

    summary = store.get_progress_summary(skill_area="short_serve")
    groups = {g.scoring_setup_key: g for g in summary.comparable_groups}
    assert set(groups.keys()) == {
        "short_serve_single_t_zone_20",
        "short_serve_two_zone_t_wide_20",
    }
    assert groups["short_serve_single_t_zone_20"].record_count == 2
    assert groups["short_serve_single_t_zone_20"].trend == "improving"
    assert groups["short_serve_two_zone_t_wide_20"].record_count == 1
    assert groups["short_serve_two_zone_t_wide_20"].trend == "baseline"
