"""SQLite persistence for search history and match results."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS searches (
    search_id        TEXT PRIMARY KEY,
    created_at       TEXT NOT NULL,
    reference_images TEXT NOT NULL,        -- JSON list of filenames
    video_files      TEXT NOT NULL,        -- JSON list of filenames
    best_score       REAL,
    num_results      INTEGER NOT NULL DEFAULT 0,
    settings_json    TEXT NOT NULL DEFAULT '{}',
    stats_json       TEXT NOT NULL DEFAULT '{}',
    status           TEXT NOT NULL DEFAULT 'completed'
);

CREATE TABLE IF NOT EXISTS results (
    result_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    search_id        TEXT NOT NULL REFERENCES searches(search_id) ON DELETE CASCADE,
    rank             INTEGER NOT NULL,
    reference_image  TEXT NOT NULL,
    video_name       TEXT NOT NULL,
    similarity       REAL NOT NULL,
    timestamp_sec    REAL NOT NULL,
    frame_number     INTEGER NOT NULL,
    bbox_json        TEXT NOT NULL,
    class_name       TEXT,
    track_id         INTEGER,
    detection_conf   REAL,
    crop_path        TEXT,
    frame_path       TEXT,
    clip_path        TEXT,
    extra_json       TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_results_search ON results(search_id);
CREATE INDEX IF NOT EXISTS idx_searches_created ON searches(created_at);
"""

_RESULT_FIELDS = (
    "rank", "reference_image", "video_name", "similarity", "timestamp_sec",
    "frame_number", "class_name", "track_id", "detection_conf",
    "crop_path", "frame_path", "clip_path",
)


class DatabaseManager:
    """Small data-access layer (one short-lived connection per call)."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path else config.DB_PATH
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._memory_conn: sqlite3.Connection | None = None
        self._init_schema()

    # ------------------------------------------------------------------ #
    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        if str(self.db_path) == ":memory:":
            if self._memory_conn is None:
                self._memory_conn = sqlite3.connect(":memory:")
                self._memory_conn.row_factory = sqlite3.Row
            conn = self._memory_conn
        else:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            if conn is not self._memory_conn:
                conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    # ------------------------------------------------------------------ #
    def create_search(
        self,
        search_id: str,
        created_at: str,
        reference_images: list[str],
        video_files: list[str],
        settings: dict[str, Any] | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO searches (search_id, created_at, reference_images, video_files, "
                "settings_json, status) VALUES (?, ?, ?, ?, ?, 'running')",
                (
                    search_id,
                    created_at,
                    json.dumps(reference_images),
                    json.dumps(video_files),
                    json.dumps(settings or {}),
                ),
            )

    def add_results(self, search_id: str, results: list[dict[str, Any]]) -> None:
        rows = []
        for r in results:
            extra = {k: v for k, v in r.items() if k not in _RESULT_FIELDS and k != "bbox"}
            rows.append(
                (
                    search_id,
                    int(r["rank"]),
                    r["reference_image"],
                    r["video_name"],
                    float(r["similarity"]),
                    float(r["timestamp_sec"]),
                    int(r["frame_number"]),
                    json.dumps(list(r["bbox"])),
                    r.get("class_name"),
                    r.get("track_id"),
                    r.get("detection_conf"),
                    r.get("crop_path"),
                    r.get("frame_path"),
                    r.get("clip_path"),
                    json.dumps(extra),
                )
            )
        with self._connect() as conn:
            conn.executemany(
                "INSERT INTO results (search_id, rank, reference_image, video_name, similarity, "
                "timestamp_sec, frame_number, bbox_json, class_name, track_id, detection_conf, "
                "crop_path, frame_path, clip_path, extra_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )

    def finish_search(
        self,
        search_id: str,
        best_score: float | None,
        num_results: int,
        stats: dict[str, Any] | None = None,
        status: str = "completed",
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE searches SET best_score=?, num_results=?, stats_json=?, status=? "
                "WHERE search_id=?",
                (best_score, num_results, json.dumps(stats or {}), status, search_id),
            )

    def update_result_paths(
        self, result_id: int, clip_path: str | None = None, frame_path: str | None = None
    ) -> None:
        with self._connect() as conn:
            if clip_path is not None:
                conn.execute("UPDATE results SET clip_path=? WHERE result_id=?", (clip_path, result_id))
            if frame_path is not None:
                conn.execute("UPDATE results SET frame_path=? WHERE result_id=?", (frame_path, result_id))

    # ------------------------------------------------------------------ #
    @staticmethod
    def _search_row(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "search_id": row["search_id"],
            "created_at": row["created_at"],
            "reference_images": json.loads(row["reference_images"]),
            "video_files": json.loads(row["video_files"]),
            "best_score": row["best_score"],
            "num_results": row["num_results"],
            "settings": json.loads(row["settings_json"]),
            "stats": json.loads(row["stats_json"]),
            "status": row["status"],
        }

    @staticmethod
    def _result_row(row: sqlite3.Row) -> dict[str, Any]:
        data = {k: row[k] for k in _RESULT_FIELDS}
        data["result_id"] = row["result_id"]
        data["search_id"] = row["search_id"]
        data["bbox"] = tuple(json.loads(row["bbox_json"]))
        data.update(json.loads(row["extra_json"]))
        return data

    def get_search(self, search_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM searches WHERE search_id=?", (search_id,)).fetchone()
        return self._search_row(row) if row else None

    def list_searches(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM searches ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._search_row(r) for r in rows]

    def get_results(self, search_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM results WHERE search_id=? ORDER BY rank ASC", (search_id,)
            ).fetchall()
        return [self._result_row(r) for r in rows]

    def count_searches(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM searches").fetchone()[0])

    # ------------------------------------------------------------------ #
    def delete_search(self, search_id: str) -> list[str]:
        """Delete a search and return the stored file paths it referenced."""
        paths: list[str] = []
        with self._connect() as conn:
            for row in conn.execute(
                "SELECT crop_path, frame_path, clip_path FROM results WHERE search_id=?",
                (search_id,),
            ):
                paths.extend(p for p in (row["crop_path"], row["frame_path"], row["clip_path"]) if p)
            conn.execute("DELETE FROM results WHERE search_id=?", (search_id,))
            conn.execute("DELETE FROM searches WHERE search_id=?", (search_id,))
        return paths

    def delete_all(self) -> list[str]:
        """Delete the entire history; returns referenced file paths."""
        paths: list[str] = []
        with self._connect() as conn:
            for row in conn.execute("SELECT crop_path, frame_path, clip_path FROM results"):
                paths.extend(p for p in (row["crop_path"], row["frame_path"], row["clip_path"]) if p)
            conn.execute("DELETE FROM results")
            conn.execute("DELETE FROM searches")
        return paths
