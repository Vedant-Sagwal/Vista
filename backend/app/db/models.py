"""Pydantic schemas for VISTA API requests and responses."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ProjectCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)


class ProjectUpdate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)


class ProjectOut(BaseModel):
    id: str
    name: str
    video_filename: str | None = None
    has_video: bool = False
    thumbnail_url: str | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    frame_count: int = 0
    duration_sec: float | None = None
    status: str
    created_at: str
    updated_at: str


class ObjectUpdateRequest(BaseModel):
    label: str = Field(..., min_length=1, max_length=64)


class ExportRequest(BaseModel):
    include_masks: bool = True
    include_boxes: bool = True
    include_ids: bool = True
    include_labels: bool = True
    include_trajectories: bool = True
    include_depth: bool = True


class ExportArtifactOut(BaseModel):
    name: str
    filename: str
    content_type: str
    size_bytes: int
    download_url: str


class ExportRecordOut(BaseModel):
    export_id: str
    project_id: str
    created_at: str
    options: ExportRequest
    artifacts: list[ExportArtifactOut]



class TrackedObjectOut(BaseModel):
    project_id: str
    global_id: int
    label: str
    color: str
    sam2_obj_id: int | None = None
    bytetrack_id: int | None = None
    state: str
    first_seen_frame: int | None = None
    last_seen_frame: int | None = None
    mean_confidence: float = 0.0
    appearance_samples: int = 0


class ObservationOut(BaseModel):
    frame_idx: int
    global_id: int
    label: str
    color: str
    bbox: list[float] | None = None
    confidence: float = 0.0
    mask_area: int = 0
    has_mask: bool = False
    mask_url: str | None = None
    rel_x: float | None = None
    rel_y: float | None = None
    rel_z: float | None = None
    is_calibrated_metric: bool = False
    state: str = "ACTIVE"


class FrameAnnotationsOut(BaseModel):
    project_id: str
    frame_idx: int
    objects: list[ObservationOut]


class PromptPoint(BaseModel):
    x: float
    y: float
    label: Literal[0, 1] = 1


class PointPromptRequest(BaseModel):
    frame_idx: int = Field(..., ge=0)
    global_id: int | None = Field(default=None, ge=1)
    label: str = Field(default="object", min_length=1, max_length=64)
    points: list[PromptPoint] = Field(..., min_length=1)
    clear_old_points: bool = False


class BoxPromptRequest(BaseModel):
    frame_idx: int = Field(..., ge=0)
    global_id: int | None = Field(default=None, ge=1)
    label: str = Field(default="object", min_length=1, max_length=64)
    box: list[float] = Field(..., min_length=4, max_length=4)


class MaskPromptRequest(BaseModel):
    frame_idx: int = Field(..., ge=0)
    global_id: int | None = Field(default=None, ge=1)
    label: str = Field(default="object", min_length=1, max_length=64)
    mask_png_base64: str


class PropagateRequest(BaseModel):
    start_frame_idx: int = Field(default=0, ge=0)
    direction: Literal["forward", "backward", "both"] = "forward"
    max_frames: int | None = Field(default=None, ge=1)


class TextDetectionRequest(BaseModel):
    frame_idx: int = Field(..., ge=0)
    text_prompt: str = Field(..., min_length=1, max_length=256)
    box_threshold: float = Field(default=0.25, ge=0.05, le=0.95)
    text_threshold: float = Field(default=0.20, ge=0.05, le=0.95)


class DetectionCandidateOut(BaseModel):
    candidate_id: int
    label: str
    confidence: float
    box: list[float]


class TextDetectionResponse(BaseModel):
    project_id: str
    frame_idx: int
    prompt_used: str
    device_used: str
    inference_sec: float
    candidates: list[DetectionCandidateOut]


class TrackingStartRequest(BaseModel):
    text_prompt: str = Field(default="", max_length=256)
    mode: Literal["auto_detect_and_track", "enrich_segmented_objects"] = "auto_detect_and_track"
    box_threshold: float = Field(default=0.25, ge=0.05, le=0.95)
    text_threshold: float = Field(default=0.20, ge=0.05, le=0.95)
    use_sam2_masks: bool = True
    estimate_depth: bool = True
    frame_stride: int = Field(default=1, ge=1, le=10)


class TrajectoryPointOut(BaseModel):
    frame_idx: int
    bbox: list[float] | None = None
    center_x: float | None = None
    center_y: float | None = None
    rel_x: float | None = None
    rel_y: float | None = None
    rel_z: float | None = None
    confidence: float = 0.0
    mask_area: int = 0
    state: str = "ACTIVE"


class ObjectTrajectoryOut(BaseModel):
    global_id: int
    label: str
    color: str
    is_calibrated_metric: bool = False
    points: list[TrajectoryPointOut]


class JobOut(BaseModel):
    job_id: str
    project_id: str
    job_type: str
    status: str
    operation: str
    current_frame: int = 0
    total_frames: int = 0
    progress_pct: float = 0.0
    fps: float = 0.0
    error: str | None = None
    created_at: str
    updated_at: str


class ObjectUpdateRequest(BaseModel):
    label: str = Field(..., min_length=1, max_length=64)


class ExportRequest(BaseModel):
    include_masks: bool = True
    include_boxes: bool = True
    include_ids: bool = True
    include_labels: bool = True
    include_trajectories: bool = True
    include_depth: bool = True


class ExportArtifactOut(BaseModel):
    name: str
    filename: str
    content_type: str
    size_bytes: int
    download_url: str


class ExportRecordOut(BaseModel):
    export_id: str
    project_id: str
    created_at: str
    options: ExportRequest
    artifacts: list[ExportArtifactOut]

