"""Grounding DINO text-prompted object discovery routes."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException
from PIL import Image

from app.db.models import (
    DetectionCandidateOut,
    TextDetectionRequest,
    TextDetectionResponse,
)
from app.dependencies import AppContainer, get_container
from app.services.video_service import get_frame_path, project_dirs

router = APIRouter(prefix="/api/projects/{project_id}/detection", tags=["detection"])


@router.post("/text-prompt", response_model=TextDetectionResponse)
async def detect_with_text_prompt(
    project_id: str,
    payload: TextDetectionRequest,
    c: AppContainer = Depends(get_container),
) -> TextDetectionResponse:
    project = c.repo.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")

    frame_path = get_frame_path(project_dirs(c.settings, project_id)["frames"], payload.frame_idx)
    if not frame_path.exists():
        raise HTTPException(status_code=404, detail=f"Frame {payload.frame_idx} not found.")

    async with c.models.inference_guard("grounding_dino_detect"):
        def _run() -> TextDetectionResponse:
            # Keep memory tidy on 8 GB Apple Silicon if another heavy model is loaded
            c.models.unload_except(keep={"grounding_dino", "sam2"})
            with Image.open(frame_path) as raw_img:
                image = raw_img.convert("RGB")
            candidates, prompt_used, elapsed = c.models.grounding_dino.detect(
                image=image,
                text_prompt=payload.text_prompt,
                box_threshold=payload.box_threshold,
                text_threshold=payload.text_threshold,
            )
            return TextDetectionResponse(
                project_id=project_id,
                frame_idx=payload.frame_idx,
                prompt_used=prompt_used,
                device_used=c.models.grounding_dino.active_device_str,
                inference_sec=elapsed,
                candidates=[
                    DetectionCandidateOut(
                        candidate_id=cand.candidate_id,
                        label=cand.label,
                        confidence=cand.confidence,
                        box=cand.box,
                    )
                    for cand in candidates
                ],
            )

        try:
            return await asyncio.to_thread(_run)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
