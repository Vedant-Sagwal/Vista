"""SQLite database initialization and connection management."""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    video_filename TEXT,
    video_path TEXT,
    thumbnail_path TEXT,
    width INTEGER,
    height INTEGER,
    fps REAL,
    frame_count INTEGER DEFAULT 0,
    duration_sec REAL,
    status TEXT NOT NULL DEFAULT 'created',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS objects (
    project_id TEXT NOT NULL,
    global_id INTEGER NOT NULL,
    label TEXT NOT NULL,
    color TEXT NOT NULL,
    sam2_obj_id INTEGER,
    bytetrack_id INTEGER,
    state TEXT NOT NULL DEFAULT 'ACTIVE',
    first_seen_frame INTEGER,
    last_seen_frame INTEGER,
    mean_confidence REAL DEFAULT 0.0,
    appearance_samples INTEGER DEFAULT 0,
    created_at TEXT NOT NULL,
    PRIMARY KEY (project_id, global_id),
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS prompts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id TEXT NOT NULL,
    global_id INTEGER NOT NULL,
    frame_idx INTEGER NOT NULL,
    prompt_type TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_prompts_project_frame
    ON prompts(project_id, frame_idx);

CREATE TABLE IF NOT EXISTS observations (
    project_id TEXT NOT NULL,
    frame_idx INTEGER NOT NULL,
    global_id INTEGER NOT NULL,
    x1 REAL,
    y1 REAL,
    x2 REAL,
    y2 REAL,
    confidence REAL DEFAULT 0.0,
    mask_area INTEGER DEFAULT 0,
    mask_path TEXT,
    rel_x REAL,
    rel_y REAL,
    rel_z REAL,
    state TEXT NOT NULL DEFAULT 'ACTIVE',
    PRIMARY KEY (project_id, frame_idx, global_id),
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_obs_project_global
    ON observations(project_id, global_id, frame_idx);

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    job_type TEXT NOT NULL,
    status TEXT NOT NULL,
    operation TEXT NOT NULL,
    current_frame INTEGER DEFAULT 0,
    total_frames INTEGER DEFAULT 0,
    progress_pct REAL DEFAULT 0.0,
    fps REAL DEFAULT 0.0,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);
"""


class Database:
    """Thread-safe SQLite wrapper using WAL mode and explicit connection locking."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def init_schema(self) -> None:
        """Create tables and indexes if they do not exist."""
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(SCHEMA_SQL)
                conn.commit()
            finally:
                conn.close()

    @contextmanager
    def session(self) -> Iterator[sqlite3.Connection]:
        """Yield a locked transactional SQLite connection."""
        with self._lock:
            conn = self._connect()
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
