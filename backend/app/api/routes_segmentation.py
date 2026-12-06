"""Interactive SAM 2 segmentation, propagation, and object deletion routes."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException

from app.db.models import (
    BoxPromptRequest,
    JobOut,
    MaskPromptRequest,
    ObjectUpdateRequest,
    PointPromptRequest,
    PropagateRequest,
    TrackedObjectOut,
)
from app.dependencies import AppContainer, get_container
from app.services.mask_service import decode_mask_base64

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/projects/{project_id}/segmentation", tags=["segmentation"])


def _validate_frame_bounds(project: dict[str, Any], frame_idx: int) -> None:
    total = int(project.get("frame_count") or 0)
    if total <= 0:
        raise HTTPException(status_code=400, detail="Upload and decode a video first.")
    if frame_idx < 0 or frame_idx >= total:
        raise HTTPException(
            status_code=400,
            detail=f"frame_idx {frame_idx} out of range [0, {total - 1}].",
        )


@router.post("/session")
async def init_segmentation_session(
    project_id: str,
    c: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    project = c.repo.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    if int(project.get("frame_count") or 0) <= 0:
        raise HTTPException(status_code=400, detail="Upload a video before starting SAM 2 session.")

    async with c.models.inference_guard("sam2_init_session"):
        await asyncio.to_thread(c.sessions.ensure_sam2_session, project_id, True)

    session = c.models.sam2.get_session(project_id)
    return {
        "project_id": project_id,
        "initialized": True,
        "num_frames": session.num_frames,
        "width": session.video_width,
        "height": session.video_height,
        "device": c.device_manager.device_str,
    }


@router.post("/points")
async def add_point_prompt(
    project_id: str,
    payload: PointPromptRequest,
    c: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    project = c.repo.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    _validate_frame_bounds(project, payload.frame_idx)

    async with c.models.inference_guard("sam2_points"):
        def _run() -> dict[str, Any]:
            c.sessions.ensure_sam2_session(project_id, replay_prompts=True)
            obj = c.sessions.resolve_or_create_object(
                project_id=project_id,
                global_id=payload.global_id,
                label=payload.label,
            )
            sam2_id = c.sessions.get_registry(project_id).ensure_sam2_id(obj.global_id)
            pts = [(p.x, p.y) for p in payload.points]
            lbls = [int(p.label) for p in payload.points]

            res = c.models.sam2.add_points_or_box(
                session_id=project_id,
                frame_idx=payload.frame_idx,
                obj_id=sam2_id,
                points=pts,
                labels=lbls,
                clear_old_points=payload.clear_old_points,
            )
            c.repo.add_prompt(
                project_id=project_id,
                global_id=obj.global_id,
                frame_idx=payload.frame_idx,
                prompt_type="points",
                payload=payload.model_dump(),
            )
            saved = c.sessions.persist_frame_segmentation(project_id, res)
            return {
                "project_id": project_id,
                "frame_idx": payload.frame_idx,
                "global_id": obj.global_id,
                "objects": saved,
            }

        try:
            return await asyncio.to_thread(_run)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/box")
async def add_box_prompt(
    project_id: str,
    payload: BoxPromptRequest,
    c: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    project = c.repo.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    _validate_frame_bounds(project, payload.frame_idx)

    async with c.models.inference_guard("sam2_box"):
        def _run() -> dict[str, Any]:
            c.sessions.ensure_sam2_session(project_id, replay_prompts=True)
            obj = c.sessions.resolve_or_create_object(
                project_id=project_id,
                global_id=payload.global_id,
                label=payload.label,
            )
            sam2_id = c.sessions.get_registry(project_id).ensure_sam2_id(obj.global_id)

            res = c.models.sam2.add_points_or_box(
                session_id=project_id,
                frame_idx=payload.frame_idx,
                obj_id=sam2_id,
                box=payload.box,
                clear_old_points=True,
            )
            c.repo.add_prompt(
                project_id=project_id,
                global_id=obj.global_id,
                frame_idx=payload.frame_idx,
                prompt_type="box",
                payload=payload.model_dump(),
            )
            saved = c.sessions.persist_frame_segmentation(project_id, res)
            return {
                "project_id": project_id,
                "frame_idx": payload.frame_idx,
                "global_id": obj.global_id,
                "objects": saved,
            }

        try:
            return await asyncio.to_thread(_run)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/mask")
async def add_mask_prompt(
    project_id: str,
    payload: MaskPromptRequest,
    c: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    project = c.repo.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    _validate_frame_bounds(project, payload.frame_idx)

    async with c.models.inference_guard("sam2_mask"):
        def _run() -> dict[str, Any]:
            c.sessions.ensure_sam2_session(project_id, replay_prompts=True)
            obj = c.sessions.resolve_or_create_object(
                project_id=project_id,
                global_id=payload.global_id,
                label=payload.label,
            )
            sam2_id = c.sessions.get_registry(project_id).ensure_sam2_id(obj.global_id)
            mask_bool = decode_mask_base64(payload.mask_png_base64)
            res = c.models.sam2.add_mask(
                session_id=project_id,
                frame_idx=payload.frame_idx,
                obj_id=sam2_id,
                mask=mask_bool,
            )
            c.repo.add_prompt(
                project_id=project_id,
                global_id=obj.global_id,
                frame_idx=payload.frame_idx,
                prompt_type="mask",
                payload=payload.model_dump(),
            )
            saved = c.sessions.persist_frame_segmentation(project_id, res)
            return {
                "project_id": project_id,
                "frame_idx": payload.frame_idx,
                "global_id": obj.global_id,
                "objects": saved,
            }

        try:
            return await asyncio.to_thread(_run)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


async def _run_propagation_task(
    c: AppContainer,
    job_id: str,
    project_id: str,
    payload: PropagateRequest,
    total_frames: int,
) -> None:
    async with c.models.inference_guard("sam2_propagate"):
        def _work() -> None:
            try:
                c.sessions.ensure_sam2_session(project_id, replay_prompts=True)
                registry = c.sessions.get_registry(project_id)
                if not registry.all_objects():
                    c.jobs.finish_job(
                        job_id,
                        status="failed",
                        operation="Failed",
                        error="Add at least one object prompt before propagating.",
                    )
                    return

                passes: list[bool]
                if payload.direction == "forward":
                    passes = [False]
                elif payload.direction == "backward":
                    passes = [True]
                else:
                    passes = [False, True]

                if payload.direction == "forward":
                    planned = (total_frames - payload.start_frame_idx)
                elif payload.direction == "backward":
                    planned = payload.start_frame_idx + 1
                else:
                    planned = total_frames
                if payload.max_frames is not None:
                    planned = min(planned, payload.max_frames * len(passes))
                planned = max(1, planned)

                processed = 0
                t0 = time.perf_counter()

                for reverse in passes:
                    direction_lbl = "Backward" if reverse else "Forward"
                    for frame_res in c.models.sam2.propagate(
                        session_id=project_id,
                        start_frame_idx=payload.start_frame_idx,
                        max_frame_num_to_track=payload.max_frames,
                        reverse=reverse,
                    ):
                        if c.jobs.is_cancelled(job_id):
                            c.jobs.finish_job(
                                job_id,
                                status="cancelled",
                                operation="Propagation cancelled",
                            )
                            return

                        c.sessions.persist_frame_segmentation(project_id, frame_res)
                        processed += 1
                        elapsed = max(1e-3, time.perf_counter() - t0)
                        c.jobs.update_progress(
                            job_id=job_id,
                            current_frame=processed,
                            total_frames=planned,
                            fps=processed / elapsed,
                            operation=f"Propagating masks ({direction_lbl})",
                        )

                c.repo.update_project(project_id, status="segmented")
                c.jobs.finish_job(
                    job_id,
                    status="completed",
                    operation="Mask propagation complete",
                )
            except Exception as exc:
                logger.exception("Propagation job %s failed", job_id)
                c.jobs.finish_job(
                    job_id,
                    status="failed",
                    operation="Propagation failed",
                    error=str(exc),
                )

        await asyncio.to_thread(_work)


@router.post("/propagate", response_model=JobOut)
async def propagate_masks(
    project_id: str,
    payload: PropagateRequest,
    background_tasks: BackgroundTasks,
    c: AppContainer = Depends(get_container),
) -> JobOut:
    project = c.repo.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    _validate_frame_bounds(project, payload.start_frame_idx)

    total_frames = int(project["frame_count"])
    job = c.jobs.start_job(
        project_id=project_id,
        job_type="segmentation_propagate",
        operation="Queued SAM 2 mask propagation",
        total_frames=total_frames,
    )
    background_tasks.add_task(_run_propagation_task, c, job["job_id"], project_id, payload, total_frames)
    return JobOut(**job)


@router.delete("/objects/{global_id}")
async def delete_segmented_object(
    project_id: str,
    global_id: int,
    c: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    project = c.repo.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    async with c.models.inference_guard("sam2_delete_object"):
        deleted = await asyncio.to_thread(c.sessions.remove_object, project_id, global_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Object not found.")
    remaining = [TrackedObjectOut(**row) for row in c.repo.list_objects(project_id)]
    return {"deleted": True, "global_id": global_id, "remaining_objects": remaining}


@router.patch("/objects/{global_id}", response_model=TrackedObjectOut)
def rename_segmented_object(
    project_id: str,
    global_id: int,
    payload: ObjectUpdateRequest,
    c: AppContainer = Depends(get_container),
) -> TrackedObjectOut:
    if c.repo.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    updated = c.repo.update_object_label(project_id, global_id, payload.label)
    if updated is None:
        raise HTTPException(status_code=404, detail="Object not found.")
    reg_obj = c.sessions.get_registry(project_id).get(global_id)
    if reg_obj is not None:
        reg_obj.label = str(updated["label"])
    return TrackedObjectOut(**updated)
