"""Background job tracking, cooperative cancellation, and SSE pub/sub."""

from __future__ import annotations

import asyncio
import json
import threading
import uuid
from typing import Any, AsyncIterator

from app.db.repository import VistaRepository


class JobManager:
    """Tracks long-running inference jobs and streams SSE progress events."""

    def __init__(self, repo: VistaRepository) -> None:
        self.repo = repo
        self._cancel_flags: dict[str, threading.Event] = {}
        self._subscribers: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]]] = {}
        self._lock = threading.Lock()

    def start_job(
        self,
        project_id: str,
        job_type: str,
        operation: str,
        total_frames: int = 0,
    ) -> dict[str, Any]:
        """Register a new job in SQLite and allocate its cancellation event."""
        job_id = uuid.uuid4().hex[:12]
        with self._lock:
            self._cancel_flags[job_id] = threading.Event()
        job = self.repo.create_job(
            job_id=job_id,
            project_id=project_id,
            job_type=job_type,
            operation=operation,
            total_frames=total_frames,
        )
        self._publish(job_id, job)
        return job

    def is_cancelled(self, job_id: str) -> bool:
        """Check whether cancellation has been requested for `job_id`."""
        with self._lock:
            ev = self._cancel_flags.get(job_id)
            return ev.is_set() if ev is not None else False

    def request_cancel(self, job_id: str) -> dict[str, Any] | None:
        """Signal cooperative cancellation for `job_id`."""
        with self._lock:
            ev = self._cancel_flags.get(job_id)
            if ev is not None:
                ev.set()
        job = self.repo.get_job(job_id)
        if job and job["status"] == "running":
            job = self.repo.update_job(job_id, operation="Cancelling...")
            if job:
                self._publish(job_id, job)
        return job

    def update_progress(
        self,
        job_id: str,
        current_frame: int,
        total_frames: int,
        fps: float = 0.0,
        operation: str | None = None,
    ) -> dict[str, Any] | None:
        """Persist updated frame progress and notify all SSE listeners."""
        pct = round(min(100.0, (current_frame / max(1, total_frames)) * 100.0), 1)
        fields: dict[str, Any] = {
            "current_frame": current_frame,
            "total_frames": total_frames,
            "progress_pct": pct,
            "fps": round(fps, 2),
        }
        if operation is not None:
            fields["operation"] = operation
        job = self.repo.update_job(job_id, **fields)
        if job:
            self._publish(job_id, job)
        return job

    def finish_job(
        self,
        job_id: str,
        status: str = "completed",
        operation: str = "Completed",
        error: str | None = None,
    ) -> dict[str, Any] | None:
        """Mark job completed/cancelled/failed and flush final SSE event."""
        fields: dict[str, Any] = {"status": status, "operation": operation, "error": error}
        if status == "completed":
            existing = self.repo.get_job(job_id)
            if existing:
                fields["progress_pct"] = 100.0
                fields["current_frame"] = existing.get("total_frames") or existing.get("current_frame", 0)
        job = self.repo.update_job(job_id, **fields)
        if job:
            self._publish(job_id, job)
        with self._lock:
            self._cancel_flags.pop(job_id, None)
        return job

    def _publish(self, job_id: str, payload: dict[str, Any]) -> None:
        with self._lock:
            subs = list(self._subscribers.get(job_id, []))
        for loop, queue in subs:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, payload)
            except RuntimeError:
                pass

    async def subscribe(self, job_id: str) -> AsyncIterator[str]:
        """Yield Server-Sent Events (`data: {...}\\n\\n`) until the job terminates."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        entry = (loop, queue)

        with self._lock:
            self._subscribers.setdefault(job_id, []).append(entry)

        try:
            current = self.repo.get_job(job_id)
            if current is not None:
                yield f"data: {json.dumps(current)}\n\n"
                if current["status"] in {"completed", "cancelled", "failed"}:
                    return

            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield f"data: {json.dumps(event)}\n\n"
                    if event.get("status") in {"completed", "cancelled", "failed"}:
                        break
                except asyncio.TimeoutError:
                    # Keepalive comment so browser EventSource stays open
                    yield ": keepalive\n\n"
                    latest = self.repo.get_job(job_id)
                    if latest and latest["status"] in {"completed", "cancelled", "failed"}:
                        yield f"data: {json.dumps(latest)}\n\n"
                        break
        finally:
            with self._lock:
                subs = self._subscribers.get(job_id, [])
                if entry in subs:
                    subs.remove(entry)
                if not subs:
                    self._subscribers.pop(job_id, None)
