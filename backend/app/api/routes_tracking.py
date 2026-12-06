"""Tracking, re-identification, timeline coverage, and 3D trajectory routes."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException

from app.db.models import (
    JobOut,
    ObjectTrajectoryOut,
    TrackedObjectOut,
    TrackingStartRequest,
    TrajectoryPointOut,
)
from app.dependencies import AppContainer, get_container

router = APIRouter(prefix="/api/projects/{project_id}/tracking", tags=["tracking"])


async def _run_tracking_task(
    c: AppContainer,
    job_id: str,
    project_id: str,
    payload: TrackingStartRequest,
) -> None:
    async with c.models.inference_guard("tracking_pipeline"):
        await asyncio.to_thread(c.tracking.run_job_sync, job_id, project_id, payload)


@router.post("/start", response_model=JobOut)
async def start_tracking(
    project_id: str,
    payload: TrackingStartRequest,
    background_tasks: BackgroundTasks,
    c: AppContainer = Depends(get_container),
) -> JobOut:
    project = c.repo.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    total_frames = int(project.get("frame_count") or 0)
    if total_frames <= 0:
        raise HTTPException(status_code=400, detail="Upload a video before starting tracking.")

    if payload.mode == "auto_detect_and_track" and not payload.text_prompt.strip():
        raise HTTPException(
            status_code=400,
            detail="Provide `text_prompt` for auto_detect_and_track mode.",
        )

    job = c.jobs.start_job(
        project_id=project_id,
        job_type="tracking",
        operation="Queued memory-augmented tracking",
        total_frames=total_frames,
    )
    background_tasks.add_task(_run_tracking_task, c, job["job_id"], project_id, payload)
    return JobOut(**job)


@router.get("/status", response_model=list[JobOut])
def tracking_status(
    project_id: str,
    c: AppContainer = Depends(get_container),
) -> list[JobOut]:
    if c.repo.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    return [JobOut(**row) for row in c.repo.list_project_jobs(project_id)]


@router.get("/objects", response_model=list[TrackedObjectOut])
def list_tracked_objects(
    project_id: str,
    c: AppContainer = Depends(get_container),
) -> list[TrackedObjectOut]:
    if c.repo.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    return [TrackedObjectOut(**row) for row in c.repo.list_objects(project_id)]


@router.get("/timeline")
def get_timeline_coverage(
    project_id: str,
    c: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    if c.repo.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    return {
        "project_id": project_id,
        "lanes": c.repo.get_timeline_coverage(project_id),
    }


@router.get("/trajectories", response_model=list[ObjectTrajectoryOut])
def get_trajectories(
    project_id: str,
    global_id: int | None = None,
    c: AppContainer = Depends(get_container),
) -> list[ObjectTrajectoryOut]:
    if c.repo.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found.")

    objects = {int(o["global_id"]): o for o in c.repo.list_objects(project_id)}
    obs_rows = c.repo.get_all_observations(project_id, global_id=global_id)

    grouped: dict[int, list[TrajectoryPointOut]] = {}
    for r in obs_rows:
        gid = int(r["global_id"])
        bbox = (
            [float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])]
            if r.get("x1") is not None
            else None
        )
        cx = (bbox[0] + bbox[2]) / 2.0 if bbox else None
        cy = (bbox[1] + bbox[3]) / 2.0 if bbox else None
        grouped.setdefault(gid, []).append(
            TrajectoryPointOut(
                frame_idx=int(r["frame_idx"]),
                bbox=bbox,
                center_x=round(cx, 2) if cx is not None else None,
                center_y=round(cy, 2) if cy is not None else None,
                rel_x=r.get("rel_x"),
                rel_y=r.get("rel_y"),
                rel_z=r.get("rel_z"),
                confidence=float(r.get("confidence") or 0.0),
                mask_area=int(r.get("mask_area") or 0),
                state=str(r.get("state") or "ACTIVE"),
            )
        )

    out: list[ObjectTrajectoryOut] = []
    for gid, pts in sorted(grouped.items()):
        obj = objects.get(gid)
        if obj is None:
            continue
        out.append(
            ObjectTrajectoryOut(
                global_id=gid,
                label=str(obj["label"]),
                color=str(obj["color"]),
                is_calibrated_metric=False,
                points=pts,
            )
        )
    return out
