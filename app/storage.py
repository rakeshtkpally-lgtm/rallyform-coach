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

"""Persistent SQLite storage for practice plans, confirmed results, and progress.

Persists across process restarts, guarantees idempotent confirmed result writes
via a UNIQUE ``idempotency_key`` constraint, and enforces comparable-only result
grouping by ``(drill_id, scoring_setup_key)``.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import sqlite3
import threading
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

from app.catalog import get_drill_by_id, load_catalog
from app.schemas import (
    CoachingSignal,
    ComparableResultGroup,
    PracticePlan,
    PracticeResultDraft,
    PracticeResultRecord,
    ProgressSummary,
    SkillArea,
)
from app.validation import (
    compute_idempotency_key,
    summarize_miss_adjustment,
    validate_result_metrics,
)

logger = logging.getLogger("rallyform.storage")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "rallyform.db"
GCS_DB_OBJECT_NAME = "rallyform.db"


def resolve_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve the SQLite file path from explicit arg, env var, or runtime default."""
    if db_path is not None:
        return Path(db_path)
    env_path = os.getenv("RALLYFORM_DB_PATH")
    if env_path:
        p = Path(env_path)
        return p if p.is_absolute() else PROJECT_ROOT / p
    if os.getenv("GOOGLE_CLOUD_AGENT_ENGINE_ID"):
        return Path("/tmp/rallyform.db")
    return DEFAULT_DB_PATH


def _format_score(record: PracticeResultRecord) -> str:
    if record.successes is not None and record.attempts is not None:
        pct = round(record.score_value * 100)
        return f"{record.successes}/{record.attempts} ({pct}%)"
    return f"{record.score_value:.1f} {record.unit}"


class PracticeStore:
    """SQLite-backed store for practice plans, confirmed results, and profiles.

    When ``RALLYFORM_DATA_BUCKET`` is configured (production Agent Runtime),
    syncs the SQLite database file from/to GCS so practice history survives
    container restarts and autoscaling.
    """

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        gcs_bucket: str | None = None,
    ) -> None:
        self.db_path = resolve_db_path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._gcs_bucket = (
            gcs_bucket
            if gcs_bucket is not None
            else os.getenv("RALLYFORM_DATA_BUCKET", "").strip()
        )
        self._sync_lock = threading.Lock()
        self._pull_from_gcs()
        self._init_schema()

    @property
    def storage_backend(self) -> str:
        return "gcs_synced_sqlite" if self._gcs_bucket else "local_sqlite"

    def _pull_from_gcs(self) -> None:
        """Download existing SQLite snapshot from GCS on startup if configured."""
        if not self._gcs_bucket or self.db_path.exists():
            return
        try:
            from google.cloud import storage as gcs

            client = gcs.Client()
            blob = client.bucket(self._gcs_bucket).blob(GCS_DB_OBJECT_NAME)
            if blob.exists():
                blob.download_to_filename(str(self.db_path))
                logger.info(
                    "Hydrated SQLite database from gs://%s/%s",
                    self._gcs_bucket,
                    GCS_DB_OBJECT_NAME,
                )
        except Exception as exc:  # pragma: no cover - defensive prod startup guard
            logger.warning("Skipping GCS pull on startup: %s", exc)

    def _push_to_gcs(self) -> None:
        """Checkpoint WAL and upload SQLite snapshot to GCS after writes."""
        if not self._gcs_bucket:
            return
        with self._sync_lock:
            try:
                from google.cloud import storage as gcs

                with self._connect() as conn:
                    conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                client = gcs.Client()
                blob = client.bucket(self._gcs_bucket).blob(GCS_DB_OBJECT_NAME)
                blob.upload_from_filename(str(self.db_path))
            except Exception as exc:  # pragma: no cover - defensive prod write guard
                logger.warning("Skipping GCS sync after write: %s", exc)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS practice_plans (
                    plan_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    player_id TEXT NOT NULL,
                    skill_area TEXT NOT NULL,
                    level TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    available_minutes INTEGER NOT NULL,
                    total_minutes INTEGER NOT NULL,
                    plan_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_plans_player_created
                    ON practice_plans(player_id, created_at DESC);

                CREATE TABLE IF NOT EXISTS practice_results (
                    record_id TEXT PRIMARY KEY,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    player_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    plan_id TEXT,
                    drill_id TEXT NOT NULL,
                    drill_name TEXT NOT NULL,
                    skill_area TEXT NOT NULL,
                    scoring_setup_key TEXT NOT NULL,
                    metric_type TEXT NOT NULL,
                    successes INTEGER,
                    attempts INTEGER,
                    score_value REAL NOT NULL,
                    unit TEXT NOT NULL,
                    miss_pattern TEXT NOT NULL,
                    notes TEXT NOT NULL,
                    raw_input TEXT NOT NULL,
                    practiced_at TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_results_player_skill
                    ON practice_results(player_id, skill_area, practiced_at DESC);

                CREATE INDEX IF NOT EXISTS idx_results_comparable
                    ON practice_results(player_id, drill_id, scoring_setup_key, practiced_at DESC);

                CREATE TABLE IF NOT EXISTS player_profiles (
                    player_id TEXT PRIMARY KEY,
                    default_level TEXT,
                    default_equipment_json TEXT,
                    notes TEXT,
                    updated_at TEXT NOT NULL
                );
                """
            )

    def save_plan(self, plan: PracticePlan) -> PracticePlan:
        """Persist a validated practice plan."""
        if not plan.validated:
            raise ValueError("Refusing to persist an unvalidated PracticePlan.")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO practice_plans (
                    plan_id, session_id, player_id, skill_area, level, mode,
                    available_minutes, total_minutes, plan_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    plan.plan_id,
                    plan.session_id,
                    plan.player_id,
                    plan.skill_area,
                    plan.level,
                    plan.mode,
                    plan.available_minutes,
                    plan.total_minutes,
                    plan.model_dump_json(),
                    plan.created_at,
                ),
            )
        self._push_to_gcs()
        return plan

    def list_recent_plans(
        self, player_id: str = "default_player", limit: int = 10
    ) -> list[dict[str, Any]]:
        """Fetch recent validated practice plans for a player."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT plan_json FROM practice_plans
                WHERE player_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (player_id, limit),
            ).fetchall()
        return [json.loads(r["plan_json"]) for r in rows]

    def save_confirmed_result(
        self, draft: PracticeResultDraft
    ) -> PracticeResultRecord:
        """Validate and idempotently persist a confirmed practice result.

        - Re-validates metrics in Python (rejects e.g. 21/20).
        - Uses UNIQUE ``idempotency_key`` so submitting the same confirmed result
          twice returns the existing single record with ``deduplicated=True``.
        """
        drill = get_drill_by_id(draft.drill_id)
        is_valid, errors, score_value = validate_result_metrics(
            drill=drill,
            successes=draft.successes,
            attempts=draft.attempts,
            score_value=draft.score_value,
        )
        if not is_valid or drill is None:
            raise ValueError("; ".join(errors) or "Invalid practice result.")

        idem_key = draft.idempotency_key or compute_idempotency_key(
            player_id=draft.player_id,
            session_id=draft.session_id,
            drill_id=drill.id,
            scoring_setup_key=drill.measurement.scoring_setup_key,
            successes=draft.successes,
            attempts=draft.attempts,
            score_value=score_value,
            miss_pattern=draft.miss_pattern,
            notes=draft.notes,
            practiced_at=draft.practiced_at,
        )

        record_id = f"RES-{uuid.uuid4().hex[:8].upper()}"
        created_at = datetime.datetime.now(datetime.UTC).isoformat()

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM practice_results WHERE idempotency_key = ?",
                (idem_key,),
            ).fetchone()
            if existing is not None:
                return self._row_to_record(existing, deduplicated=True)

            try:
                conn.execute(
                    """
                    INSERT INTO practice_results (
                        record_id, idempotency_key, player_id, session_id, plan_id,
                        drill_id, drill_name, skill_area, scoring_setup_key,
                        metric_type, successes, attempts, score_value, unit,
                        miss_pattern, notes, raw_input, practiced_at, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record_id,
                        idem_key,
                        draft.player_id,
                        draft.session_id,
                        draft.plan_id,
                        drill.id,
                        drill.name,
                        drill.skill_area,
                        drill.measurement.scoring_setup_key,
                        drill.measurement.metric_type,
                        draft.successes,
                        draft.attempts,
                        score_value,
                        drill.measurement.unit,
                        draft.miss_pattern,
                        draft.notes,
                        draft.raw_input,
                        draft.practiced_at,
                        created_at,
                    ),
                )
            except sqlite3.IntegrityError:
                # Handles concurrent identical submissions safely.
                row = conn.execute(
                    "SELECT * FROM practice_results WHERE idempotency_key = ?",
                    (idem_key,),
                ).fetchone()
                if row is not None:
                    return self._row_to_record(row, deduplicated=True)
                raise

            row = conn.execute(
                "SELECT * FROM practice_results WHERE record_id = ?",
                (record_id,),
            ).fetchone()
            saved = self._row_to_record(row, deduplicated=False)
        self._push_to_gcs()
        return saved

    def _row_to_record(
        self, row: sqlite3.Row, *, deduplicated: bool = False
    ) -> PracticeResultRecord:
        return PracticeResultRecord(
            record_id=row["record_id"],
            draft_id=row["record_id"],
            idempotency_key=row["idempotency_key"],
            player_id=row["player_id"],
            session_id=row["session_id"],
            plan_id=row["plan_id"],
            drill_id=row["drill_id"],
            drill_name=row["drill_name"],
            skill_area=row["skill_area"],
            scoring_setup_key=row["scoring_setup_key"],
            metric_type=row["metric_type"],
            successes=row["successes"],
            attempts=row["attempts"],
            score_value=float(row["score_value"]),
            unit=row["unit"],
            miss_pattern=row["miss_pattern"],
            notes=row["notes"],
            raw_input=row["raw_input"],
            practiced_at=row["practiced_at"],
            created_at=row["created_at"],
            is_valid=True,
            validation_errors=[],
            deduplicated=deduplicated,
        )

    def list_results(
        self,
        *,
        player_id: str = "default_player",
        skill_area: SkillArea | None = None,
        drill_id: str | None = None,
        scoring_setup_key: str | None = None,
        limit: int = 20,
    ) -> list[PracticeResultRecord]:
        """Query persisted confirmed practice results."""
        clauses = ["player_id = ?"]
        params: list[Any] = [player_id]
        if skill_area:
            clauses.append("skill_area = ?")
            params.append(skill_area)
        if drill_id:
            clauses.append("drill_id = ?")
            params.append(drill_id)
        if scoring_setup_key:
            clauses.append("scoring_setup_key = ?")
            params.append(scoring_setup_key)

        sql = (
            "SELECT * FROM practice_results WHERE "
            + " AND ".join(clauses)
            + " ORDER BY practiced_at DESC, created_at DESC LIMIT ?"
        )
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [self._row_to_record(r) for r in rows]

    def get_progress_summary(
        self,
        *,
        player_id: str = "default_player",
        skill_area: SkillArea | None = None,
        drill_id: str | None = None,
        scoring_setup_key: str | None = None,
        limit: int = 20,
    ) -> ProgressSummary:
        """Build comparable progress groups and deterministic personalization advice.

        Strictly compares results ONLY when ``drill_id`` AND ``scoring_setup_key`` match.
        """
        records = self.list_results(
            player_id=player_id,
            skill_area=skill_area,
            drill_id=drill_id,
            scoring_setup_key=scoring_setup_key,
            limit=limit,
        )
        recent_plans = self.list_recent_plans(player_id=player_id, limit=10)
        catalog = load_catalog()

        if not records:
            skill_label = skill_area.replace("_", " ") if skill_area else "this skill"
            return ProgressSummary(
                player_id=player_id,
                skill_area=skill_area,
                has_history_for_skill=False,
                coaching_signal="baseline",
                coaching_explanation=(
                    f"No recorded practice history for {skill_label} yet. "
                    "Use this first session to establish a measurable baseline."
                ),
                recommended_drill_id=(
                    "srv_solo_single_zone_t"
                    if skill_area == "short_serve"
                    else ("fw_solo_split_step_front" if skill_area == "footwork" else None)
                ),
                recent_results=[],
                comparable_groups=[],
                recent_plans=recent_plans,
            )

        grouped: dict[tuple[str, str], list[PracticeResultRecord]] = defaultdict(list)
        for rec in records:
            grouped[(rec.drill_id, rec.scoring_setup_key)].append(rec)

        comparable_groups: list[ComparableResultGroup] = []
        for (g_drill_id, g_setup_key), group_records in grouped.items():
            # group_records are ordered newest first; reverse for chronological trend.
            chronological = list(reversed(group_records))
            latest = chronological[-1]
            best = max(chronological, key=lambda r: r.score_value)
            if len(chronological) == 1:
                trend = "baseline"
            else:
                delta = chronological[-1].score_value - chronological[-2].score_value
                if delta >= 0.05:
                    trend = "improving"
                elif delta <= -0.05:
                    trend = "declining"
                else:
                    trend = "steady"

            drill = get_drill_by_id(g_drill_id, catalog=catalog)
            target_desc = (
                drill.measurement.target_description
                if drill
                else f"Track {latest.unit}"
            )
            comparable_groups.append(
                ComparableResultGroup(
                    drill_id=g_drill_id,
                    drill_name=latest.drill_name,
                    skill_area=latest.skill_area,
                    scoring_setup_key=g_setup_key,
                    unit=latest.unit,
                    target_description=target_desc,
                    record_count=len(group_records),
                    latest_score_display=_format_score(latest),
                    best_score_display=_format_score(best),
                    trend=trend,
                    records=group_records,
                )
            )

        # Derive personalization signal from the most recent recorded result.
        latest_record = records[0]
        latest_drill = get_drill_by_id(latest_record.drill_id, catalog=catalog)
        signal: CoachingSignal = "repeat"
        recommended_drill_id: str | None = latest_record.drill_id
        explanation = ""

        if latest_drill is not None:
            rate = latest_record.score_value
            score_label = _format_score(latest_record)
            miss_note = (
                f" (miss pattern: {latest_record.miss_pattern})"
                if latest_record.miss_pattern and latest_record.miss_pattern != "none"
                else ""
            )
            cue = summarize_miss_adjustment(
                latest_drill, latest_record.miss_pattern, rate
            )

            if rate < latest_drill.measurement.simplify_below_rate:
                signal = "simplify"
                # If already a multi-zone or partner drill, simplify to single-zone drill;
                # if already single-zone T-target, keep single target zone and simplify tempo/cue.
                if latest_drill.skill_area == "short_serve" and latest_drill.target_zones > 1:
                    recommended_drill_id = (
                        latest_drill.simplify_to_drill_id or "srv_solo_single_zone_t"
                    )
                elif latest_drill.skill_area == "short_serve":
                    recommended_drill_id = "srv_solo_single_zone_t"
                else:
                    recommended_drill_id = (
                        latest_drill.simplify_to_drill_id or latest_drill.id
                    )
            elif rate >= latest_drill.measurement.progress_at_or_above_rate:
                signal = "progress"
                recommended_drill_id = (
                    latest_drill.progress_to_drill_id or latest_drill.id
                )
            else:
                signal = "repeat"
                recommended_drill_id = latest_drill.id

            explanation = (
                f"Latest recorded {latest_drill.name} result: {score_label}{miss_note}. "
                f"{cue}"
            )

        return ProgressSummary(
            player_id=player_id,
            skill_area=skill_area,
            has_history_for_skill=True,
            coaching_signal=signal,
            coaching_explanation=explanation,
            recommended_drill_id=recommended_drill_id,
            recent_results=records,
            comparable_groups=comparable_groups,
            recent_plans=recent_plans,
        )

    def upsert_player_profile(
        self,
        *,
        player_id: str = "default_player",
        default_level: str | None = None,
        default_equipment: list[str] | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        """Persist player preferences across restarts."""
        now = datetime.datetime.now(datetime.UTC).isoformat()
        existing = self.get_player_profile(player_id)
        level = default_level if default_level is not None else existing.get("default_level")
        equipment = (
            default_equipment
            if default_equipment is not None
            else existing.get("default_equipment", [])
        )
        merged_notes = notes if notes is not None else existing.get("notes", "")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO player_profiles (
                    player_id, default_level, default_equipment_json, notes, updated_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(player_id) DO UPDATE SET
                    default_level = excluded.default_level,
                    default_equipment_json = excluded.default_equipment_json,
                    notes = excluded.notes,
                    updated_at = excluded.updated_at
                """,
                (player_id, level, json.dumps(equipment), merged_notes, now),
            )
        return self.get_player_profile(player_id)

    def get_player_profile(self, player_id: str = "default_player") -> dict[str, Any]:
        """Load persisted player preferences."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM player_profiles WHERE player_id = ?",
                (player_id,),
            ).fetchone()
        if row is None:
            return {
                "player_id": player_id,
                "default_level": None,
                "default_equipment": [],
                "notes": "",
                "updated_at": None,
            }
        return {
            "player_id": row["player_id"],
            "default_level": row["default_level"],
            "default_equipment": json.loads(row["default_equipment_json"] or "[]"),
            "notes": row["notes"] or "",
            "updated_at": row["updated_at"],
        }


_DEFAULT_STORE: PracticeStore | None = None


def get_store(db_path: str | Path | None = None) -> PracticeStore:
    """Return a PracticeStore instance (singleton when using default path)."""
    global _DEFAULT_STORE
    resolved = resolve_db_path(db_path)
    if db_path is not None:
        return PracticeStore(resolved)
    if _DEFAULT_STORE is None or _DEFAULT_STORE.db_path != resolved:
        _DEFAULT_STORE = PracticeStore(resolved)
    return _DEFAULT_STORE
