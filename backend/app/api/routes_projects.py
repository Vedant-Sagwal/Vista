"""System health, project CRUD, and job SSE progress routes."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from app.db.models import JobOut, ProjectCreate, ProjectOut, ProjectUpdate
from app.dependencies import AppContainer, get_container
from app.services.video_service import delete_project_files, ensure_project_dirs

router = APIRouter(prefix="/api", tags=["projects"])


def _format_project(row: dict[str, Any]) -> ProjectOut:
    video_path = row.get("video_path")
    thumb_path = row.get("thumbnail_path")
    has_video = bool(video_path and Path(video_path).exists())
    has_thumb = bool(thumb_path and Path(thumb_path).exists())
    return ProjectOut(
        id=row["id"],
        name=row["name"],
        video_filename=row.get("video_filename"),
        has_video=has_video,
        thumbnail_url=f"/api/projects/{row['id']}/thumbnail" if has_thumb else None,
        width=row.get("width"),
        height=row.get("height"),
        fps=row.get("fps"),
        frame_count=int(row.get("frame_count") or 0),
        duration_sec=row.get("duration_sec"),
        status=row["status"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


@router.get("/health")
def health_check(c: AppContainer = Depends(get_container)) -> dict[str, Any]:
    return {"status": "ok", **c.models.status()}


@router.post("/system/unload")
async def unload_idle_models(c: AppContainer = Depends(get_container)) -> dict[str, Any]:
    """Release loaded model weights & SAM 2 cache to free MPS unified memory."""
    async with c.models.inference_guard("system_unload"):
        c.models.unload_except(keep=set())
    return {"status": "unloaded", **c.models.status()}


@router.post("/projects", response_model=ProjectOut, status_code=201)
def create_project(
    payload: ProjectCreate,
    c: AppContainer = Depends(get_container),
) -> ProjectOut:
    project_id = uuid.uuid4().hex[:12]
    ensure_project_dirs(c.settings, project_id)
    row = c.repo.create_project(project_id=project_id, name=payload.name.strip())
    return _format_project(row)


@router.get("/projects", response_model=list[ProjectOut])
def list_projects(c: AppContainer = Depends(get_container)) -> list[ProjectOut]:
    return [_format_project(row) for row in c.repo.list_projects()]


@router.get("/projects/{project_id}", response_model=ProjectOut)
def get_project(
    project_id: str,
    c: AppContainer = Depends(get_container),
) -> ProjectOut:
    row = c.repo.get_project(project_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    return _format_project(row)


@router.patch("/projects/{project_id}", response_model=ProjectOut)
def update_project(
    project_id: str,
    payload: ProjectUpdate,
    c: AppContainer = Depends(get_container),
) -> ProjectOut:
    row = c.repo.update_project(project_id, name=payload.name.strip())
    if row is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    return _format_project(row)


@router.delete("/projects/{project_id}")
def delete_project(
    project_id: str,
    c: AppContainer = Depends(get_container),
) -> dict[str, bool]:
    if c.models.sam2.has_session(project_id):
        c.models.sam2.close_session(project_id)
    deleted = c.repo.delete_project(project_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Project not found.")
    delete_project_files(c.settings, project_id)
    return {"deleted": True}


@router.get("/projects/{project_id}/jobs/{job_id}", response_model=JobOut)
def get_job_status(
    project_id: str,
    job_id: str,
    c: AppContainer = Depends(get_container),
) -> JobOut:
    job = c.repo.get_job(job_id)
    if job is None or job["project_id"] != project_id:
        raise HTTPException(status_code=404, detail="Job not found.")
    return JobOut(**job)


@router.post("/projects/{project_id}/jobs/{job_id}/cancel", response_model=JobOut)
def cancel_job(
    project_id: str,
    job_id: str,
    c: AppContainer = Depends(get_container),
) -> JobOut:
    job = c.repo.get_job(job_id)
    if job is None or job["project_id"] != project_id:
        raise HTTPException(status_code=404, detail="Job not found.")
    updated = c.jobs.request_cancel(job_id)
    if updated is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return JobOut(**updated)


@router.get("/projects/{project_id}/jobs/{job_id}/events")
async def stream_job_events(
    project_id: str,
    job_id: str,
    c: AppContainer = Depends(get_container),
) -> StreamingResponse:
    job = c.repo.get_job(job_id)
    if job is None or job["project_id"] != project_id:
        raise HTTPException(status_code=404, detail="Job not found.")
    return StreamingResponse(
        c.jobs.subscribe(job_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
