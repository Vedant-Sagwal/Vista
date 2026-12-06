"""Video upload, frame serving, annotation lookup, and mask PNG routes."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse

from app.api.routes_projects import _format_project
from app.db.models import FrameAnnotationsOut, ObservationOut, ProjectOut
from app.dependencies import AppContainer, get_container
from app.services.mask_service import render_tinted_mask_png_bytes
from app.services.video_service import (
    check_disk_space,
    ensure_project_dirs,
    extract_frames_and_metadata,
    get_frame_path,
    project_dirs,
    sanitize_filename,
    save_upload_to_disk,
)

router = APIRouter(prefix="/api/projects/{project_id}", tags=["video"])


@router.post("/upload", response_model=ProjectOut)
async def upload_video(
    project_id: str,
    file: UploadFile = File(...),
    c: AppContainer = Depends(get_container),
) -> ProjectOut:
    project = c.repo.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")

    safe_name = sanitize_filename(file.filename or "video.mp4")
    ext = Path(safe_name).suffix.lower()
    if ext not in c.settings.allowed_video_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{ext}'. Allowed: {', '.join(c.settings.allowed_video_extensions)}",
        )

    try:
        check_disk_space(c.settings.projects_dir, c.settings.min_free_disk_mb)
    except RuntimeError as exc:
        raise HTTPException(status_code=507, detail=str(exc)) from exc

    dirs = ensure_project_dirs(c.settings, project_id)
    dest_path = dirs["source"] / safe_name
    thumbnail_path = dirs["root"] / "thumbnail.jpg"

    try:
        await save_upload_to_disk(file, dest_path, max_mb=c.settings.max_upload_mb)
    except ValueError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    finally:
        await file.close()

    # Reset any prior SAM 2 session or tracking state when replacing a video
    if c.models.sam2.has_session(project_id):
        c.models.sam2.close_session(project_id)
    c.repo.clear_tracking_data(project_id)
    c.sessions.reset_registry(project_id)

    try:
        meta = await asyncio.to_thread(
            extract_frames_and_metadata,
            dest_path,
            dirs["frames"],
            thumbnail_path,
            c.settings.frame_jpeg_quality,
        )
    except Exception as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Failed to decode video: {exc}") from exc

    updated = c.repo.update_project(
        project_id,
        video_filename=safe_name,
        video_path=str(meta.video_path),
        thumbnail_path=str(meta.thumbnail_path),
        width=meta.width,
        height=meta.height,
        fps=meta.fps,
        frame_count=meta.frame_count,
        duration_sec=meta.duration_sec,
        status="ready",
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    return _format_project(updated)


@router.get("/video")
def get_video(
    project_id: str,
    c: AppContainer = Depends(get_container),
) -> FileResponse:
    project = c.repo.get_project(project_id)
    if project is None or not project.get("video_path"):
        raise HTTPException(status_code=404, detail="Project video not found.")
    video_path = Path(project["video_path"])
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Video file missing from disk.")
    return FileResponse(path=video_path, filename=project.get("video_filename") or video_path.name)


@router.get("/thumbnail")
def get_thumbnail(
    project_id: str,
    c: AppContainer = Depends(get_container),
) -> FileResponse:
    project = c.repo.get_project(project_id)
    if project is None or not project.get("thumbnail_path"):
        raise HTTPException(status_code=404, detail="Thumbnail not found.")
    thumb_path = Path(project["thumbnail_path"])
    if not thumb_path.exists():
        raise HTTPException(status_code=404, detail="Thumbnail missing from disk.")
    return FileResponse(path=thumb_path, media_type="image/jpeg")


@router.get("/frames/{frame_index}")
def get_frame(
    project_id: str,
    frame_index: int,
    c: AppContainer = Depends(get_container),
) -> FileResponse:
    project = c.repo.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    if frame_index < 0:
        raise HTTPException(status_code=400, detail="frame_index must be >= 0.")
    frame_path = get_frame_path(project_dirs(c.settings, project_id)["frames"], frame_index)
    if not frame_path.exists():
        raise HTTPException(status_code=404, detail=f"Frame {frame_index} not found.")
    return FileResponse(
        path=frame_path,
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@router.get("/frames/{frame_index}/annotations", response_model=FrameAnnotationsOut)
def get_frame_annotations(
    project_id: str,
    frame_index: int,
    c: AppContainer = Depends(get_container),
) -> FrameAnnotationsOut:
    project = c.repo.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    rows = c.repo.get_frame_observations(project_id, frame_index)
    objects: list[ObservationOut] = []
    for r in rows:
        bbox = (
            [float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])]
            if r.get("x1") is not None
            else None
        )
        mask_path = r.get("mask_path")
        has_mask = bool(mask_path and Path(mask_path).exists())
        gid = int(r["global_id"])
        objects.append(
            ObservationOut(
                frame_idx=int(r["frame_idx"]),
                global_id=gid,
                label=str(r["label"]),
                color=str(r["color"]),
                bbox=bbox,
                confidence=float(r.get("confidence") or 0.0),
                mask_area=int(r.get("mask_area") or 0),
                has_mask=has_mask,
                mask_url=(
                    f"/api/projects/{project_id}/masks/{frame_index}/{gid}.png"
                    if has_mask
                    else None
                ),
                rel_x=r.get("rel_x"),
                rel_y=r.get("rel_y"),
                rel_z=r.get("rel_z"),
                is_calibrated_metric=False,
                state=str(r.get("state") or "ACTIVE"),
            )
        )
    return FrameAnnotationsOut(project_id=project_id, frame_idx=frame_index, objects=objects)


@router.get("/masks/{frame_index}/{global_id}.png")
def get_mask_png(
    project_id: str,
    frame_index: int,
    global_id: int,
    alpha: int = Query(default=130, ge=0, le=255),
    c: AppContainer = Depends(get_container),
) -> Response:
    obj = c.repo.get_object(project_id, global_id)
    if obj is None:
        raise HTTPException(status_code=404, detail="Object not found.")
    mask_path = project_dirs(c.settings, project_id)["masks"] / f"{frame_index:06d}_{global_id}.png"
    png_bytes = render_tinted_mask_png_bytes(mask_path, hex_color=str(obj["color"]), alpha=alpha)
    if png_bytes is None:
        raise HTTPException(status_code=404, detail="Mask not found for this frame.")
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )
