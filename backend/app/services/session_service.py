"""Project session, ObjectRegistry hydration, and SAM 2 mask persistence service."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from app.config import Settings
from app.core.model_manager import ModelManager
from app.core.object_registry import ObjectRegistry, RegisteredObject
from app.db.repository import VistaRepository
from app.engines.sam2_engine import FrameSegmentationResult
from app.services.mask_service import decode_mask_base64, save_binary_mask
from app.services.video_service import project_dirs

logger = logging.getLogger(__name__)


class ProjectSessionService:
    """Manages per-project ObjectRegistry state and SAM 2 sessions."""

    def __init__(
        self,
        settings: Settings,
        repo: VistaRepository,
        models: ModelManager,
    ) -> None:
        self.settings = settings
        self.repo = repo
        self.models = models
        self._registries: dict[str, ObjectRegistry] = {}

    def get_registry(self, project_id: str) -> ObjectRegistry:
        """Return cached ObjectRegistry or rehydrate it from SQLite `objects`."""
        if project_id not in self._registries:
            rows = self.repo.list_objects(project_id)
            next_gid = self.repo.next_global_id(project_id)
            reg = ObjectRegistry.from_rows(rows)
            reg._next_global_id = max(reg._next_global_id, next_gid)
            self._registries[project_id] = reg
        return self._registries[project_id]

    def reset_registry(self, project_id: str) -> ObjectRegistry:
        """Drop cached registry so it reloads cleanly from SQLite."""
        self._registries.pop(project_id, None)
        return self.get_registry(project_id)

    def ensure_sam2_session(self, project_id: str, replay_prompts: bool = True) -> None:
        """Initialize SAM 2 inference state for `project_id` if not already active."""
        if self.models.sam2.has_session(project_id):
            return

        dirs = project_dirs(self.settings, project_id)
        frames_dir = dirs["frames"]
        if not frames_dir.exists() or not any(frames_dir.glob("*.jpg")):
            raise ValueError("Project does not have extracted frames yet. Upload a video first.")

        # Unload other heavy engines on 8 GB M1 before loading SAM 2 video state
        self.models.unload_except(keep={"sam2"})
        self.models.sam2.create_session(
            session_id=project_id,
            video_source=frames_dir,
            offload_video_to_cpu=True,
            offload_state_to_cpu=False,
        )

        if replay_prompts:
            self._replay_saved_prompts(project_id)

    def _replay_saved_prompts(self, project_id: str) -> None:
        """Replay stored SQLite prompts so resumed projects regain SAM 2 session state."""
        prompts = self.repo.list_prompts(project_id)
        if not prompts:
            return

        registry = self.get_registry(project_id)
        logger.info("Replaying %d saved prompts for project '%s'.", len(prompts), project_id)
        for p in prompts:
            gid = int(p["global_id"])
            obj = registry.get(gid)
            if obj is None:
                continue
            sam2_id = registry.ensure_sam2_id(gid)
            frame_idx = int(p["frame_idx"])
            payload = p["payload"]
            ptype = p["prompt_type"]
            try:
                if ptype == "points":
                    pts = [(pt["x"], pt["y"]) for pt in payload["points"]]
                    lbls = [int(pt["label"]) for pt in payload["points"]]
                    self.models.sam2.add_points_or_box(
                        session_id=project_id,
                        frame_idx=frame_idx,
                        obj_id=sam2_id,
                        points=pts,
                        labels=lbls,
                        clear_old_points=bool(payload.get("clear_old_points", False)),
                    )
                elif ptype == "box":
                    self.models.sam2.add_points_or_box(
                        session_id=project_id,
                        frame_idx=frame_idx,
                        obj_id=sam2_id,
                        box=payload["box"],
                        clear_old_points=True,
                    )
                elif ptype == "mask":
                    mask_bool = decode_mask_base64(payload["mask_png_base64"])
                    self.models.sam2.add_mask(
                        session_id=project_id,
                        frame_idx=frame_idx,
                        obj_id=sam2_id,
                        mask=mask_bool,
                    )
            except Exception as exc:
                logger.warning("Failed to replay prompt %s: %s", p.get("id"), exc)

    def resolve_or_create_object(
        self,
        project_id: str,
        global_id: int | None,
        label: str,
    ) -> RegisteredObject:
        """Return existing object by `global_id` or register a new one with SAM 2 ID."""
        registry = self.get_registry(project_id)
        if global_id is not None:
            existing = registry.get(global_id)
            if existing is None:
                raise KeyError(f"Object global_id={global_id} not found in project.")
            registry.ensure_sam2_id(global_id)
            self.sync_object_to_db(project_id, existing)
            return existing

        obj = registry.create_object(label=label, assign_sam2_id=True)
        self.sync_object_to_db(project_id, obj)
        return obj

    def sync_object_to_db(self, project_id: str, obj: RegisteredObject) -> None:
        self.repo.upsert_object(
            project_id=project_id,
            global_id=obj.global_id,
            label=obj.label,
            color=obj.color,
            sam2_obj_id=obj.sam2_obj_id,
            bytetrack_id=obj.bytetrack_id,
            state=obj.state,
            first_seen_frame=obj.first_seen_frame,
            last_seen_frame=obj.last_seen_frame,
            mean_confidence=obj.mean_confidence,
            appearance_samples=obj.appearance_samples,
        )

    def persist_frame_segmentation(
        self,
        project_id: str,
        frame_result: FrameSegmentationResult,
    ) -> list[dict[str, Any]]:
        """Save binary PNG masks on disk and upsert frame observations in SQLite."""
        registry = self.get_registry(project_id)
        masks_dir = project_dirs(self.settings, project_id)["masks"]
        saved_items: list[dict[str, Any]] = []

        for sam2_id, mask_out in frame_result.objects.items():
            gid = registry.global_for_sam2(sam2_id)
            if gid is None:
                continue
            obj = registry.get(gid)
            if obj is None:
                continue

            mask_path: str | None = None
            if mask_out.area > 0:
                saved_path = save_binary_mask(
                    masks_dir=masks_dir,
                    frame_idx=frame_result.frame_idx,
                    global_id=gid,
                    mask_bool=mask_out.mask,
                )
                mask_path = str(saved_path)

            obj.record_observation(
                frame_idx=frame_result.frame_idx,
                confidence=mask_out.confidence,
                state="ACTIVE",
            )
            self.sync_object_to_db(project_id, obj)
            self.repo.upsert_observation(
                project_id=project_id,
                frame_idx=frame_result.frame_idx,
                global_id=gid,
                bbox=mask_out.bbox,
                confidence=mask_out.confidence,
                mask_area=mask_out.area,
                mask_path=mask_path,
                state="ACTIVE",
            )
            saved_items.append(
                {
                    "global_id": gid,
                    "label": obj.label,
                    "color": obj.color,
                    "bbox": mask_out.bbox,
                    "area": mask_out.area,
                    "confidence": mask_out.confidence,
                    "has_mask": mask_out.area > 0,
                }
            )
        return saved_items

    def remove_object(self, project_id: str, global_id: int) -> bool:
        """Delete an object from SAM 2 session, ObjectRegistry, SQLite, and mask disk files."""
        registry = self.get_registry(project_id)
        obj = registry.remove_object(global_id)
        if obj is not None and obj.sam2_obj_id is not None and self.models.sam2.has_session(project_id):
            try:
                self.models.sam2.remove_object(project_id, obj.sam2_obj_id)
            except Exception as exc:
                logger.warning("SAM 2 remove_object warning: %s", exc)

        masks_dir = project_dirs(self.settings, project_id)["masks"]
        if masks_dir.exists():
            for p in masks_dir.glob(f"*_{global_id}.png"):
                p.unlink(missing_ok=True)
        emb_path = project_dirs(self.settings, project_id)["embeddings"] / f"{global_id}.npy"
        emb_path.unlink(missing_ok=True)

        return self.repo.delete_object(project_id, global_id)
