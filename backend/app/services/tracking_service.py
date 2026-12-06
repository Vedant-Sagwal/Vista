"""Integrated Tracking, Re-Identification, SAM 2 Refinement, and 3D Depth Pipeline.

Uses staged execution on Apple M1 (8 GB unified memory):
- Stage 1: Grounding DINO + ByteTrack + DINOv2 + TrackMemoryBank + ObjectRegistry
- Stage 2 (optional): SAM 2 mask propagation seeded from tracked global boxes
- Stage 3 (optional): Depth Anything V2 Small (strictly ONCE per frame), sampling
  median relative depth inside SAM 2 masks (preferred) or bounding boxes.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
from PIL import Image

from app.config import Settings
from app.core.model_manager import ModelManager
from app.core.object_registry import ObjectRegistry
from app.db.models import TrackingStartRequest
from app.db.repository import VistaRepository
from app.engines.tracker import (
    DynamicClassMapper,
    TrackMemoryBank,
    associate_frame_with_memory,
    create_bytetrack,
    step_bytetrack,
)
from app.services.job_manager import JobManager
from app.services.mask_service import load_binary_mask
from app.services.session_service import ProjectSessionService
from app.services.video_service import get_frame_path, project_dirs

logger = logging.getLogger(__name__)


class TrackingPipelineService:
    """Coordinates full multi-model tracking and 3D enrichment jobs."""

    def __init__(
        self,
        settings: Settings,
        repo: VistaRepository,
        models: ModelManager,
        sessions: ProjectSessionService,
        jobs: JobManager,
    ) -> None:
        self.settings = settings
        self.repo = repo
        self.models = models
        self.sessions = sessions
        self.jobs = jobs

    def run_job_sync(
        self,
        job_id: str,
        project_id: str,
        request: TrackingStartRequest,
    ) -> None:
        """Execute tracking or enrichment synchronously inside a worker thread."""
        project = self.repo.get_project(project_id)
        if project is None:
            self.jobs.finish_job(job_id, status="failed", error="Project not found.")
            return

        total_frames = int(project.get("frame_count") or 0)
        if total_frames <= 0:
            self.jobs.finish_job(job_id, status="failed", error="Video has no extracted frames.")
            return

        try:
            if request.mode == "enrich_segmented_objects":
                self._enrich_existing_objects(job_id, project_id, project, request)
            else:
                self._run_auto_detect_and_track(job_id, project_id, project, request)
        except Exception as exc:
            logger.exception("Tracking job %s failed", job_id)
            self.jobs.finish_job(job_id, status="failed", operation="Failed", error=str(exc))

    def _run_auto_detect_and_track(
        self,
        job_id: str,
        project_id: str,
        project: dict,
        request: TrackingStartRequest,
    ) -> None:
        if not request.text_prompt.strip():
            raise ValueError("`text_prompt` is required for auto_detect_and_track mode.")

        dirs = project_dirs(self.settings, project_id)
        frames_dir = dirs["frames"]
        total_frames = int(project["frame_count"])
        fps_video = float(project.get("fps") or 25.0)
        stride = max(1, int(request.frame_stride))
        frame_indices = list(range(0, total_frames, stride))

        # Reset previous tracking data for a clean global tracking run
        if self.models.sam2.has_session(project_id):
            self.models.sam2.close_session(project_id)
        self.repo.clear_tracking_data(project_id)
        for p in dirs["masks"].glob("*.png"):
            p.unlink(missing_ok=True)
        for p in dirs["embeddings"].glob("*.npy"):
            p.unlink(missing_ok=True)
        registry = self.sessions.reset_registry(project_id)

        # ------------------------------------------------------------------
        # Stage 1: Grounding DINO + ByteTrack + DINOv2 + TrackMemoryBank
        # ------------------------------------------------------------------
        self.models.unload_except(keep={"grounding_dino", "dinov2"})
        detector = self.models.grounding_dino
        embedder = self.models.dinov2
        detector.load()
        embedder.load()

        bt_tracker = create_bytetrack(fps=fps_video / stride)
        class_mapper = DynamicClassMapper()
        memory_bank = TrackMemoryBank()

        seed_boxes: dict[int, tuple[int, list[float]]] = {}  # gid -> (first_frame_idx, box)
        t_stage1 = time.perf_counter()

        for step_i, frame_idx in enumerate(frame_indices, start=1):
            if self.jobs.is_cancelled(job_id):
                self.jobs.finish_job(job_id, status="cancelled", operation="Cancelled by user")
                return

            frame_path = get_frame_path(frames_dir, frame_idx)
            with Image.open(frame_path) as raw_img:
                image = raw_img.convert("RGB")

            candidates, _, _ = detector.detect(
                image=image,
                text_prompt=request.text_prompt,
                box_threshold=request.box_threshold,
                text_threshold=request.text_threshold,
            )

            if candidates:
                boxes = np.array([c.box for c in candidates], dtype=np.float32)
                scores = np.array([c.confidence for c in candidates], dtype=np.float32)
                labels = [c.label for c in candidates]
            else:
                boxes = np.empty((0, 4), dtype=np.float32)
                scores = np.empty((0,), dtype=np.float32)
                labels = []

            tracked = step_bytetrack(bt_tracker, boxes, scores, labels, class_mapper)
            resolved = associate_frame_with_memory(
                tracked=tracked,
                image=image,
                frame_idx=frame_idx,
                registry=registry,
                memory_bank=memory_bank,
                embedder=embedder,
                class_mapper=class_mapper,
            )

            for item in resolved:
                gid = int(item["resolved_gid"])
                box = item["box"]
                if gid not in seed_boxes:
                    seed_boxes[gid] = (frame_idx, box)
                self.repo.upsert_observation(
                    project_id=project_id,
                    frame_idx=frame_idx,
                    global_id=gid,
                    bbox=box,
                    confidence=float(item["confidence"]),
                    state=str(item["state"]),
                )

            for obj in registry.all_objects():
                self.sessions.sync_object_to_db(project_id, obj)

            elapsed = max(1e-3, time.perf_counter() - t_stage1)
            self.jobs.update_progress(
                job_id=job_id,
                current_frame=step_i,
                total_frames=len(frame_indices),
                fps=step_i / elapsed,
                operation=f"Stage 1/3: Detecting & Tracking ({len(registry.all_objects())} objects)",
            )

        memory_bank.save_embeddings_to_disk(dirs["embeddings"])

        # ------------------------------------------------------------------
        # Stage 2 (Optional): SAM 2 Masks Seeded from Tracked Global Objects
        # ------------------------------------------------------------------
        if request.use_sam2_masks and seed_boxes:
            self.models.unload_except(keep=set())
            self.sessions.ensure_sam2_session(project_id, replay_prompts=False)

            for gid, (seed_frame, box) in seed_boxes.items():
                if self.jobs.is_cancelled(job_id):
                    self.jobs.finish_job(job_id, status="cancelled", operation="Cancelled by user")
                    return
                sam2_id = registry.ensure_sam2_id(gid)
                obj = registry.get(gid)
                if obj is not None:
                    self.sessions.sync_object_to_db(project_id, obj)
                res = self.models.sam2.add_points_or_box(
                    session_id=project_id,
                    frame_idx=seed_frame,
                    obj_id=sam2_id,
                    box=box,
                    clear_old_points=True,
                )
                self.sessions.persist_frame_segmentation(project_id, res)

            min_seed_frame = min(sf for sf, _ in seed_boxes.values())
            t_stage2 = time.perf_counter()
            step_i = 0
            prop_passes: list[tuple[int, bool]] = [(min_seed_frame, False)]
            if min_seed_frame > 0:
                prop_passes.append((min_seed_frame, True))

            for start_idx, rev in prop_passes:
                for frame_res in self.models.sam2.propagate(
                    project_id,
                    start_frame_idx=start_idx,
                    reverse=rev,
                ):
                    if self.jobs.is_cancelled(job_id):
                        self.jobs.finish_job(
                            job_id, status="cancelled", operation="Cancelled by user"
                        )
                        return
                    step_i += 1
                    self.sessions.persist_frame_segmentation(project_id, frame_res)
                    elapsed = max(1e-3, time.perf_counter() - t_stage2)
                    self.jobs.update_progress(
                        job_id=job_id,
                        current_frame=min(step_i, total_frames),
                        total_frames=total_frames,
                        fps=step_i / elapsed,
                        operation="Stage 2/3: Generating SAM 2 Object Masks",
                    )

        # ------------------------------------------------------------------
        # Stage 3 (Optional): Depth Anything V2 Small (Once Per Frame)
        # ------------------------------------------------------------------
        if request.estimate_depth and registry.all_objects():
            self._run_depth_pass(
                job_id=job_id,
                project_id=project_id,
                total_frames=total_frames,
                operation_prefix="Stage 3/3: Estimating Relative 3D Depth",
            )
            if self.jobs.is_cancelled(job_id):
                return

        self.repo.update_project(project_id, status="tracked")
        self.jobs.finish_job(job_id, status="completed", operation="Tracking & 3D analysis complete")

    def _enrich_existing_objects(
        self,
        job_id: str,
        project_id: str,
        project: dict,
        request: TrackingStartRequest,
    ) -> None:
        """Compute DINOv2 embeddings and once-per-frame 3D depth for existing SAM 2 objects."""
        dirs = project_dirs(self.settings, project_id)
        frames_dir = dirs["frames"]
        total_frames = int(project["frame_count"])
        registry = self.sessions.get_registry(project_id)
        objects = registry.all_objects()
        if not objects:
            raise ValueError("No segmented objects exist yet. Segment at least one object first.")

        # Extract DINOv2 appearance samples for each object where observed
        self.models.unload_except(keep={"dinov2"})
        embedder = self.models.dinov2
        embedder.load()
        memory_bank = TrackMemoryBank()

        for obj in objects:
            obs_list = self.repo.get_all_observations(project_id, global_id=obj.global_id)
            if not obs_list:
                continue
            # Sample up to 10 evenly spaced observations per object for appearance profile
            step = max(1, len(obs_list) // 10)
            for idx, obs in enumerate(obs_list[::step]):
                if self.jobs.is_cancelled(job_id):
                    self.jobs.finish_job(job_id, status="cancelled", operation="Cancelled by user")
                    return
                if obs.get("x1") is None:
                    continue
                bbox = [obs["x1"], obs["y1"], obs["x2"], obs["y2"]]
                frame_path = get_frame_path(frames_dir, int(obs["frame_idx"]))
                if not frame_path.exists():
                    continue
                with Image.open(frame_path) as raw_img:
                    img = raw_img.convert("RGB")
                from app.engines.tracker import crop_bbox

                crop = crop_bbox(img, bbox)
                if crop is None:
                    continue
                emb = embedder.embed_crop(crop)
                if obj.global_id not in memory_bank.tracks:
                    memory_bank.register_track(
                        global_id=obj.global_id,
                        class_name=obj.label,
                        bbox=bbox,
                        embedding=emb,
                        frame_idx=int(obs["frame_idx"]),
                        confidence=float(obs.get("confidence") or 0.0),
                    )
                else:
                    memory_bank.update_track(
                        global_id=obj.global_id,
                        bbox=bbox,
                        embedding=emb,
                        frame_idx=int(obs["frame_idx"]),
                        confidence=float(obs.get("confidence") or 0.0),
                    )
            if obj.global_id in memory_bank.tracks:
                obj.appearance_samples = len(memory_bank.tracks[obj.global_id].embeddings)
                self.sessions.sync_object_to_db(project_id, obj)

        memory_bank.save_embeddings_to_disk(dirs["embeddings"])

        if request.estimate_depth:
            self._run_depth_pass(
                job_id=job_id,
                project_id=project_id,
                total_frames=total_frames,
                operation_prefix="Estimating Relative 3D Depth (once/frame)",
            )
            if self.jobs.is_cancelled(job_id):
                return

        self.repo.update_project(project_id, status="tracked")
        self.jobs.finish_job(job_id, status="completed", operation="3D depth & appearance enriched")

    def _run_depth_pass(
        self,
        job_id: str,
        project_id: str,
        total_frames: int,
        operation_prefix: str,
    ) -> None:
        """Compute ONE depth map per observed frame and populate `(rel_x, rel_y, rel_z)`."""
        dirs = project_dirs(self.settings, project_id)
        frames_dir = dirs["frames"]

        self.models.unload_except(keep={"depth"})
        depth_engine = self.models.depth
        depth_engine.load()

        all_obs = self.repo.get_all_observations(project_id)
        obs_by_frame: dict[int, list[dict]] = {}
        for row in all_obs:
            obs_by_frame.setdefault(int(row["frame_idx"]), []).append(row)

        sorted_frames = sorted(obs_by_frame.keys())
        t_start = time.perf_counter()

        for step_i, frame_idx in enumerate(sorted_frames, start=1):
            if self.jobs.is_cancelled(job_id):
                self.jobs.finish_job(job_id, status="cancelled", operation="Cancelled by user")
                return

            frame_path = get_frame_path(frames_dir, frame_idx)
            if not frame_path.exists():
                continue

            with Image.open(frame_path) as raw_img:
                image = raw_img.convert("RGB")

            # Strictly ONE depth inference call for the entire frame
            depth_map = depth_engine.estimate_depth_map(image)

            for obs in obs_by_frame[frame_idx]:
                mask = None
                if obs.get("mask_path"):
                    mask = load_binary_mask(Path(obs["mask_path"]))
                bbox = (
                    [obs["x1"], obs["y1"], obs["x2"], obs["y2"]]
                    if obs.get("x1") is not None
                    else None
                )
                coords = depth_engine.extract_object_3d(depth_map, bbox=bbox, mask=mask)
                if coords is not None:
                    self.repo.upsert_observation(
                        project_id=project_id,
                        frame_idx=frame_idx,
                        global_id=int(obs["global_id"]),
                        bbox=bbox,
                        rel_x=coords[0],
                        rel_y=coords[1],
                        rel_z=coords[2],
                        state=str(obs.get("state") or "ACTIVE"),
                    )

            elapsed = max(1e-3, time.perf_counter() - t_start)
            self.jobs.update_progress(
                job_id=job_id,
                current_frame=step_i,
                total_frames=max(1, len(sorted_frames)),
                fps=step_i / elapsed,
                operation=operation_prefix,
            )
