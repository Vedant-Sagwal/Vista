"""SQLite repository functions for projects, objects, prompts, observations, and jobs."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from app.db.database import Database


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


class VistaRepository:
    """Data-access layer over SQLite for VISTA persistence."""

    def __init__(self, db: Database) -> None:
        self.db = db

    # ------------------------------------------------------------------
    # Projects
    # ------------------------------------------------------------------
    def create_project(self, project_id: str, name: str) -> dict[str, Any]:
        now = utc_now_iso()
        with self.db.session() as conn:
            conn.execute(
                """
                INSERT INTO projects (id, name, status, created_at, updated_at)
                VALUES (?, ?, 'created', ?, ?)
                """,
                (project_id, name, now, now),
            )
            row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        return dict(row)

    def list_projects(self) -> list[dict[str, Any]]:
        with self.db.session() as conn:
            rows = conn.execute(
                "SELECT * FROM projects ORDER BY updated_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_project(self, project_id: str) -> dict[str, Any] | None:
        with self.db.session() as conn:
            row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        return dict(row) if row is not None else None

    def update_project(self, project_id: str, **fields: Any) -> dict[str, Any] | None:
        if not fields:
            return self.get_project(project_id)
        allowed = {
            "name",
            "video_filename",
            "video_path",
            "thumbnail_path",
            "width",
            "height",
            "fps",
            "frame_count",
            "duration_sec",
            "status",
        }
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return self.get_project(project_id)
        updates["updated_at"] = utc_now_iso()
        clauses = ", ".join(f"{col} = ?" for col in updates)
        values = list(updates.values()) + [project_id]
        with self.db.session() as conn:
            conn.execute(f"UPDATE projects SET {clauses} WHERE id = ?", values)
            row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        return dict(row) if row is not None else None

    def delete_project(self, project_id: str) -> bool:
        with self.db.session() as conn:
            cur = conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
        return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Objects
    # ------------------------------------------------------------------
    def upsert_object(
        self,
        project_id: str,
        global_id: int,
        label: str,
        color: str,
        sam2_obj_id: int | None = None,
        bytetrack_id: int | None = None,
        state: str = "ACTIVE",
        first_seen_frame: int | None = None,
        last_seen_frame: int | None = None,
        mean_confidence: float = 0.0,
        appearance_samples: int = 0,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.db.session() as conn:
            existing = conn.execute(
                "SELECT * FROM objects WHERE project_id = ? AND global_id = ?",
                (project_id, global_id),
            ).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO objects (
                        project_id, global_id, label, color, sam2_obj_id, bytetrack_id,
                        state, first_seen_frame, last_seen_frame, mean_confidence,
                        appearance_samples, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        project_id,
                        global_id,
                        label,
                        color,
                        sam2_obj_id,
                        bytetrack_id,
                        state,
                        first_seen_frame,
                        last_seen_frame,
                        mean_confidence,
                        appearance_samples,
                        now,
                    ),
                )
            else:
                new_first = existing["first_seen_frame"]
                if first_seen_frame is not None:
                    new_first = (
                        first_seen_frame
                        if new_first is None
                        else min(int(new_first), int(first_seen_frame))
                    )
                new_last = existing["last_seen_frame"]
                if last_seen_frame is not None:
                    new_last = (
                        last_seen_frame
                        if new_last is None
                        else max(int(new_last), int(last_seen_frame))
                    )
                conn.execute(
                    """
                    UPDATE objects
                    SET label = ?,
                        color = ?,
                        sam2_obj_id = COALESCE(?, sam2_obj_id),
                        bytetrack_id = COALESCE(?, bytetrack_id),
                        state = ?,
                        first_seen_frame = ?,
                        last_seen_frame = ?,
                        mean_confidence = ?,
                        appearance_samples = MAX(appearance_samples, ?)
                    WHERE project_id = ? AND global_id = ?
                    """,
                    (
                        label,
                        color,
                        sam2_obj_id,
                        bytetrack_id,
                        state,
                        new_first,
                        new_last,
                        mean_confidence,
                        appearance_samples,
                        project_id,
                        global_id,
                    ),
                )
            row = conn.execute(
                "SELECT * FROM objects WHERE project_id = ? AND global_id = ?",
                (project_id, global_id),
            ).fetchone()
        return dict(row)

    def list_objects(self, project_id: str) -> list[dict[str, Any]]:
        with self.db.session() as conn:
            rows = conn.execute(
                "SELECT * FROM objects WHERE project_id = ? ORDER BY global_id ASC",
                (project_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_object(self, project_id: str, global_id: int) -> dict[str, Any] | None:
        with self.db.session() as conn:
            row = conn.execute(
                "SELECT * FROM objects WHERE project_id = ? AND global_id = ?",
                (project_id, global_id),
            ).fetchone()
        return dict(row) if row is not None else None

    def next_global_id(self, project_id: str) -> int:
        with self.db.session() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(global_id), 0) + 1 AS next_id FROM objects WHERE project_id = ?",
                (project_id,),
            ).fetchone()
        return int(row["next_id"])

    def delete_object(self, project_id: str, global_id: int) -> bool:
        with self.db.session() as conn:
            conn.execute(
                "DELETE FROM observations WHERE project_id = ? AND global_id = ?",
                (project_id, global_id),
            )
            conn.execute(
                "DELETE FROM prompts WHERE project_id = ? AND global_id = ?",
                (project_id, global_id),
            )
            cur = conn.execute(
                "DELETE FROM objects WHERE project_id = ? AND global_id = ?",
                (project_id, global_id),
            )
        return cur.rowcount > 0

    def update_object_label(
        self, project_id: str, global_id: int, label: str
    ) -> dict[str, Any] | None:
        clean_label = label.strip() or "object"
        with self.db.session() as conn:
            cur = conn.execute(
                "UPDATE objects SET label = ? WHERE project_id = ? AND global_id = ?",
                (clean_label, project_id, global_id),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute(
                "SELECT * FROM objects WHERE project_id = ? AND global_id = ?",
                (project_id, global_id),
            ).fetchone()
        return dict(row) if row is not None else None

    def clear_tracking_data(self, project_id: str) -> None:
        with self.db.session() as conn:
            conn.execute("DELETE FROM observations WHERE project_id = ?", (project_id,))
            conn.execute("DELETE FROM prompts WHERE project_id = ?", (project_id,))
            conn.execute("DELETE FROM objects WHERE project_id = ?", (project_id,))

    # ------------------------------------------------------------------
    # Prompts
    # ------------------------------------------------------------------
    def add_prompt(
        self,
        project_id: str,
        global_id: int,
        frame_idx: int,
        prompt_type: str,
        payload: dict[str, Any],
    ) -> int:
        now = utc_now_iso()
        with self.db.session() as conn:
            cur = conn.execute(
                """
                INSERT INTO prompts (project_id, global_id, frame_idx, prompt_type, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (project_id, global_id, frame_idx, prompt_type, json.dumps(payload), now),
            )
            return int(cur.lastrowid)

    def list_prompts(self, project_id: str) -> list[dict[str, Any]]:
        with self.db.session() as conn:
            rows = conn.execute(
                "SELECT * FROM prompts WHERE project_id = ? ORDER BY id ASC",
                (project_id,),
            ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["payload"] = json.loads(item.pop("payload_json"))
            out.append(item)
        return out

    # ------------------------------------------------------------------
    # Observations
    # ------------------------------------------------------------------
    def upsert_observation(
        self,
        project_id: str,
        frame_idx: int,
        global_id: int,
        bbox: list[float] | None,
        confidence: float = 0.0,
        mask_area: int = 0,
        mask_path: str | None = None,
        rel_x: float | None = None,
        rel_y: float | None = None,
        rel_z: float | None = None,
        state: str = "ACTIVE",
    ) -> None:
        x1, y1, x2, y2 = bbox if bbox is not None else (None, None, None, None)
        with self.db.session() as conn:
            conn.execute(
                """
                INSERT INTO observations (
                    project_id, frame_idx, global_id,
                    x1, y1, x2, y2, confidence, mask_area, mask_path,
                    rel_x, rel_y, rel_z, state
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(project_id, frame_idx, global_id) DO UPDATE SET
                    x1 = COALESCE(excluded.x1, observations.x1),
                    y1 = COALESCE(excluded.y1, observations.y1),
                    x2 = COALESCE(excluded.x2, observations.x2),
                    y2 = COALESCE(excluded.y2, observations.y2),
                    confidence = CASE
                        WHEN excluded.confidence > 0 THEN excluded.confidence
                        ELSE observations.confidence
                    END,
                    mask_area = CASE
                        WHEN excluded.mask_area > 0 THEN excluded.mask_area
                        ELSE observations.mask_area
                    END,
                    mask_path = COALESCE(excluded.mask_path, observations.mask_path),
                    rel_x = COALESCE(excluded.rel_x, observations.rel_x),
                    rel_y = COALESCE(excluded.rel_y, observations.rel_y),
                    rel_z = COALESCE(excluded.rel_z, observations.rel_z),
                    state = excluded.state
                """,
                (
                    project_id,
                    frame_idx,
                    global_id,
                    x1,
                    y1,
                    x2,
                    y2,
                    confidence,
                    mask_area,
                    mask_path,
                    rel_x,
                    rel_y,
                    rel_z,
                    state,
                ),
            )

    def get_frame_observations(self, project_id: str, frame_idx: int) -> list[dict[str, Any]]:
        with self.db.session() as conn:
            rows = conn.execute(
                """
                SELECT obs.*, obj.label, obj.color
                FROM observations obs
                JOIN objects obj
                  ON obs.project_id = obj.project_id AND obs.global_id = obj.global_id
                WHERE obs.project_id = ? AND obs.frame_idx = ?
                ORDER BY obs.global_id ASC
                """,
                (project_id, frame_idx),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_all_observations(
        self, project_id: str, global_id: int | None = None
    ) -> list[dict[str, Any]]:
        with self.db.session() as conn:
            if global_id is not None:
                rows = conn.execute(
                    """
                    SELECT obs.*, obj.label, obj.color
                    FROM observations obs
                    JOIN objects obj
                      ON obs.project_id = obj.project_id AND obs.global_id = obj.global_id
                    WHERE obs.project_id = ? AND obs.global_id = ?
                    ORDER BY obs.frame_idx ASC
                    """,
                    (project_id, global_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT obs.*, obj.label, obj.color
                    FROM observations obs
                    JOIN objects obj
                      ON obs.project_id = obj.project_id AND obs.global_id = obj.global_id
                    WHERE obs.project_id = ?
                    ORDER BY obs.global_id ASC, obs.frame_idx ASC
                    """,
                    (project_id,),
                ).fetchall()
        return [dict(r) for r in rows]

    def get_timeline_coverage(self, project_id: str) -> dict[int, list[int]]:
        """Return `{global_id: sorted_frame_indices}` for bottom timeline lanes."""
        with self.db.session() as conn:
            rows = conn.execute(
                """
                SELECT global_id, frame_idx
                FROM observations
                WHERE project_id = ?
                ORDER BY global_id ASC, frame_idx ASC
                """,
                (project_id,),
            ).fetchall()
        coverage: dict[int, list[int]] = {}
        for row in rows:
            coverage.setdefault(int(row["global_id"]), []).append(int(row["frame_idx"]))
        return coverage

    # ------------------------------------------------------------------
    # Jobs
    # ------------------------------------------------------------------
    def create_job(
        self,
        job_id: str,
        project_id: str,
        job_type: str,
        operation: str,
        total_frames: int = 0,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.db.session() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, project_id, job_type, status, operation,
                    current_frame, total_frames, progress_pct, fps, created_at, updated_at
                ) VALUES (?, ?, ?, 'running', ?, 0, ?, 0.0, 0.0, ?, ?)
                """,
                (job_id, project_id, job_type, operation, total_frames, now, now),
            )
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return dict(row)

    def update_job(self, job_id: str, **fields: Any) -> dict[str, Any] | None:
        allowed = {"status", "operation", "current_frame", "total_frames", "progress_pct", "fps", "error"}
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return self.get_job(job_id)
        updates["updated_at"] = utc_now_iso()
        clauses = ", ".join(f"{col} = ?" for col in updates)
        values = list(updates.values()) + [job_id]
        with self.db.session() as conn:
            conn.execute(f"UPDATE jobs SET {clauses} WHERE job_id = ?", values)
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return dict(row) if row is not None else None

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self.db.session() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return dict(row) if row is not None else None

    def list_project_jobs(self, project_id: str) -> list[dict[str, Any]]:
        with self.db.session() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs WHERE project_id = ? ORDER BY created_at DESC LIMIT 20",
                (project_id,),
            ).fetchall()
        return [dict(r) for r in rows]
