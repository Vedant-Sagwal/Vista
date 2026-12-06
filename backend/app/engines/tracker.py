"""Appearance embedding, ByteTrack association, and TrackMemoryBank re-ID engine.

Fixes every tracking & memory bug identified in `docs/PROJECT_AUDIT.md`:
1. Single unified DINOv2 embedder with <2px crop clamping/guard.
2. Dynamic class-name <-> class-ID mapping (never drops classes like 'sheep').
3. Explicit `ObjectRegistry` bridging ByteTrack local IDs and global identities,
   invalidating stale local IDs after `local_id_max_gap` frames.
4. Multi-factor re-identification combining class consistency, appearance cosine
   similarity, spatial/motion distance, time decay, margin check, and
   multi-frame confirmation (`recovery_hits >= confirm_frames`).
5. Active-ID exclusion prevents one active global ID from binding to two
   detections in the same frame.
6. Non-destructive dormant archiving (lost tracks are kept in memory rather than
   permanently deleted at 90 frames).
"""

from __future__ import annotations

import logging
import math
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import supervision as sv
import torch
import torch.nn.functional as F
from PIL import Image
from trackers import ByteTrackTracker

from app.core.device_manager import DeviceManager
from app.core.object_registry import ObjectRegistry

logger = logging.getLogger(__name__)


def crop_bbox(image: Image.Image, box: list[float] | np.ndarray, min_size: int = 4) -> Image.Image | None:
    """Safely crop an RGB box region, returning None if degenerate."""
    width, height = image.size
    if width < min_size or height < min_size:
        return None
    x1, y1, x2, y2 = [int(round(float(v))) for v in box]
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width))
    y2 = max(0, min(y2, height))
    if (x2 - x1) < min_size or (y2 - y1) < min_size:
        return None
    return image.crop((x1, y1, x2, y2))


def bbox_center(box: np.ndarray | list[float]) -> tuple[float, float]:
    return (float(box[0]) + float(box[2])) * 0.5, (float(box[1]) + float(box[3])) * 0.5


def bbox_iou(box_a: np.ndarray | list[float], box_b: np.ndarray | list[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
    bx1, by1, bx2, by2 = [float(v) for v in box_b]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0 else 0.0


def cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    """Compute cosine similarity between two 1D L2-normalized tensors."""
    return float(F.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).item())


class DINOv2Embedder:
    """Appearance feature extractor using pretrained `facebook/dinov2-small`."""

    def __init__(
        self,
        device_manager: DeviceManager,
        model_id: str = "facebook/dinov2-small",
    ) -> None:
        self.device_manager = device_manager
        self.model_id = model_id
        self._processor: Any = None
        self._model: Any = None
        self._active_device: torch.device = device_manager.device
        self.load_time_sec: float | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._processor is not None

    def load(self) -> None:
        if self.is_loaded:
            return
        from transformers import AutoImageProcessor, AutoModel

        start = time.perf_counter()
        target = self.device_manager.device
        logger.info("Loading DINOv2 (%s) on %s...", self.model_id, target.type)
        self._processor = AutoImageProcessor.from_pretrained(self.model_id)
        try:
            model = AutoModel.from_pretrained(self.model_id).to(target)
            self._active_device = target
        except Exception as exc:
            logger.warning("DINOv2 failed on %s (%s); using CPU.", target.type, exc)
            model = AutoModel.from_pretrained(self.model_id).to("cpu")
            self._active_device = torch.device("cpu")
        model.eval()
        self._model = model
        self.device_manager.synchronize()
        self.load_time_sec = round(time.perf_counter() - start, 3)

    def unload(self) -> None:
        self._model = None
        self._processor = None
        self.device_manager.empty_cache()

    def embed_crop(self, crop: Image.Image) -> torch.Tensor:
        """Extract normalized 384-d CPU embedding from an RGB PIL crop."""
        if crop.size[0] < 2 or crop.size[1] < 2:
            raise ValueError(f"Object crop too small for DINOv2: {crop.size}")
        self.load()
        inputs = self._processor(images=crop.convert("RGB"), return_tensors="pt").to(
            self._active_device
        )
        with self.device_manager.inference_mode():
            outputs = self._model(**inputs)
            embedding = outputs.last_hidden_state[:, 0, :]
            embedding = F.normalize(embedding, p=2, dim=1)
        return embedding[0].detach().cpu()


@dataclass
class TrackMemory:
    """Persistent appearance, motion, and spatial history for one global identity."""

    global_id: int
    class_name: str
    bbox: np.ndarray
    embeddings: deque[torch.Tensor] = field(default_factory=lambda: deque(maxlen=12))
    velocity_xy: tuple[float, float] = (0.0, 0.0)
    last_seen_frame: int = -1
    state: str = "ACTIVE"  # ACTIVE | LOST | DORMANT
    confidence: float = 0.0
    recovery_hits: int = 0
    pending_reid_source: int | None = None

    def mean_embedding(self) -> torch.Tensor | None:
        if not self.embeddings:
            return None
        stacked = torch.stack(list(self.embeddings), dim=0).mean(dim=0)
        return F.normalize(stacked, p=2, dim=0)


@dataclass
class PendingReIDCandidate:
    """Tracks multi-frame confirmation before merging a new local ID into a lost global ID."""

    candidate_gid: int
    hits: int
    last_frame: int


class TrackMemoryBank:
    """Memory-augmented global identity & re-identification manager."""

    def __init__(
        self,
        embedding_history: int = 12,
        lost_to_dormant_frames: int = 90,
        max_reid_age: int = 450,
        min_reid_similarity: float = 0.76,
        min_reid_margin: float = 0.05,
        confirm_frames: int = 2,
        strong_similarity_bypass: float = 0.90,
        local_id_max_gap: int = 5,
    ) -> None:
        self.embedding_history = embedding_history
        self.lost_to_dormant_frames = lost_to_dormant_frames
        self.max_reid_age = max_reid_age
        self.min_reid_similarity = min_reid_similarity
        self.min_reid_margin = min_reid_margin
        self.confirm_frames = confirm_frames
        self.strong_similarity_bypass = strong_similarity_bypass
        self.local_id_max_gap = local_id_max_gap

        self.tracks: dict[int, TrackMemory] = {}
        self.pending_by_local: dict[int, PendingReIDCandidate] = {}

    def register_track(
        self,
        global_id: int,
        class_name: str,
        bbox: list[float] | np.ndarray,
        embedding: torch.Tensor | None,
        frame_idx: int,
        confidence: float,
    ) -> TrackMemory:
        track = TrackMemory(
            global_id=global_id,
            class_name=class_name,
            bbox=np.asarray(bbox, dtype=np.float32),
            embeddings=deque(maxlen=self.embedding_history),
            last_seen_frame=frame_idx,
            state="ACTIVE",
            confidence=float(confidence),
        )
        if embedding is not None:
            track.embeddings.append(embedding.clone())
        self.tracks[global_id] = track
        return track

    def update_track(
        self,
        global_id: int,
        bbox: list[float] | np.ndarray,
        embedding: torch.Tensor | None,
        frame_idx: int,
        confidence: float,
        recovered: bool = False,
    ) -> TrackMemory:
        track = self.tracks[global_id]
        new_box = np.asarray(bbox, dtype=np.float32)

        dt = max(1, frame_idx - track.last_seen_frame)
        if track.last_seen_frame >= 0 and dt <= 10:
            old_cx, old_cy = bbox_center(track.bbox)
            new_cx, new_cy = bbox_center(new_box)
            vx = (new_cx - old_cx) / dt
            vy = (new_cy - old_cy) / dt
            # Exponential smoothing of velocity
            track.velocity_xy = (
                0.6 * track.velocity_xy[0] + 0.4 * vx,
                0.6 * track.velocity_xy[1] + 0.4 * vy,
            )

        track.bbox = new_box
        if embedding is not None:
            track.embeddings.append(embedding.clone())
        track.last_seen_frame = frame_idx
        track.confidence = float(confidence)
        track.state = "RECOVERED" if recovered else "ACTIVE"
        track.recovery_hits = 0
        return track

    def mark_unseen(self, frame_idx: int, visible_global_ids: set[int]) -> None:
        """Transition unseen tracks to LOST or DORMANT without deleting appearance memory."""
        for gid, track in self.tracks.items():
            if gid in visible_global_ids:
                continue
            age = frame_idx - track.last_seen_frame
            if age > self.lost_to_dormant_frames:
                track.state = "DORMANT"
            else:
                track.state = "LOST"

        # Prune stale pending confirmations
        stale_locals = [
            lid for lid, p in self.pending_by_local.items() if frame_idx - p.last_frame > 4
        ]
        for lid in stale_locals:
            del self.pending_by_local[lid]

    def score_reid_candidates(
        self,
        class_name: str,
        bbox: list[float] | np.ndarray,
        embedding: torch.Tensor | None,
        frame_idx: int,
        frame_diag: float,
        used_global_ids: set[int],
    ) -> list[tuple[float, float, int]]:
        """Score lost/dormant candidates combining appearance, motion, and age.

        Returns sorted list of `(combined_score, raw_cosine_similarity, gid)`.
        """
        if embedding is None:
            return []

        det_cx, det_cy = bbox_center(bbox)
        det_w = max(1.0, float(bbox[2]) - float(bbox[0]))
        det_h = max(1.0, float(bbox[3]) - float(bbox[1]))

        scored: list[tuple[float, float, int]] = []
        for gid, track in self.tracks.items():
            if gid in used_global_ids:
                continue
            if track.class_name != class_name:
                continue

            age = frame_idx - track.last_seen_frame
            if age < 1 or age > self.max_reid_age:
                continue

            ref_emb = track.mean_embedding()
            if ref_emb is None:
                continue

            sim = cosine_similarity(ref_emb, embedding)
            if sim < self.min_reid_similarity:
                continue

            # Motion-predicted position clamped to reasonable horizon
            pred_horizon = min(age, 15)
            last_cx, last_cy = bbox_center(track.bbox)
            pred_cx = last_cx + track.velocity_xy[0] * pred_horizon
            pred_cy = last_cy + track.velocity_xy[1] * pred_horizon

            dist = math.hypot(det_cx - pred_cx, det_cy - pred_cy)
            norm_dist = dist / max(1.0, frame_diag)
            # Spatial gate: reject impossible jumps in short gaps
            max_allowed_norm_dist = min(0.75, 0.18 + 0.015 * age)
            if norm_dist > max_allowed_norm_dist:
                continue

            # Scale consistency check
            trk_w = max(1.0, float(track.bbox[2]) - float(track.bbox[0]))
            trk_h = max(1.0, float(track.bbox[3]) - float(track.bbox[1]))
            area_ratio = min(det_w * det_h, trk_w * trk_h) / max(det_w * det_h, trk_w * trk_h)
            if area_ratio < 0.25:
                continue

            spatial_score = max(0.0, 1.0 - norm_dist / max_allowed_norm_dist)
            age_decay = max(0.0, 1.0 - (age / max(1, self.max_reid_age)))
            combined = 0.72 * sim + 0.20 * spatial_score + 0.08 * age_decay
            scored.append((combined, sim, gid))

        scored.sort(key=lambda item: item[0], reverse=True)
        return scored

    def match_or_confirm_reid(
        self,
        local_id: int,
        class_name: str,
        bbox: list[float] | np.ndarray,
        embedding: torch.Tensor | None,
        frame_idx: int,
        frame_diag: float,
        used_global_ids: set[int],
    ) -> int | None:
        """Attempt multi-factor re-ID with optional multi-frame confirmation."""
        candidates = self.score_reid_candidates(
            class_name=class_name,
            bbox=bbox,
            embedding=embedding,
            frame_idx=frame_idx,
            frame_diag=frame_diag,
            used_global_ids=used_global_ids,
        )
        if not candidates:
            self.pending_by_local.pop(local_id, None)
            return None

        best_score, best_sim, best_gid = candidates[0]
        if len(candidates) > 1:
            second_score = candidates[1][0]
            if (best_score - second_score) < self.min_reid_margin:
                # Ambiguous visual match between competing identities
                return None

        # High-confidence unambiguous match recovers immediately;
        # borderline matches require `confirm_frames` consecutive hits.
        if best_sim >= self.strong_similarity_bypass or self.confirm_frames <= 1:
            self.pending_by_local.pop(local_id, None)
            return best_gid

        pending = self.pending_by_local.get(local_id)
        if pending is not None and pending.candidate_gid == best_gid and (frame_idx - pending.last_frame) <= 2:
            pending.hits += 1
            pending.last_frame = frame_idx
        else:
            pending = PendingReIDCandidate(candidate_gid=best_gid, hits=1, last_frame=frame_idx)
            self.pending_by_local[local_id] = pending

        if pending.hits >= self.confirm_frames:
            self.pending_by_local.pop(local_id, None)
            return best_gid
        return None

    def save_embeddings_to_disk(self, embeddings_dir: Path) -> None:
        """Persist compact per-object embedding history arrays outside SQLite."""
        embeddings_dir.mkdir(parents=True, exist_ok=True)
        for gid, track in self.tracks.items():
            if not track.embeddings:
                continue
            arr = torch.stack(list(track.embeddings), dim=0).numpy().astype(np.float32)
            np.save(str(embeddings_dir / f"{gid}.npy"), arr)


class DynamicClassMapper:
    """Maintains consistent class_name <-> integer class_id mapping per run."""

    def __init__(self) -> None:
        self._name_to_id: dict[str, int] = {}
        self._id_to_name: dict[int, str] = {}

    def get_id(self, name: str) -> int:
        norm = name.strip().lower() or "object"
        if norm not in self._name_to_id:
            cid = len(self._name_to_id)
            self._name_to_id[norm] = cid
            self._id_to_name[cid] = norm
        return self._name_to_id[norm]

    def get_name(self, class_id: int) -> str:
        return self._id_to_name.get(int(class_id), "object")


def create_bytetrack(fps: float) -> ByteTrackTracker:
    """Instantiate a fresh ByteTrackTracker calibrated to the video's FPS."""
    safe_fps = float(fps) if (np.isfinite(fps) and fps > 0) else 25.0
    return ByteTrackTracker(
        lost_track_buffer=30,
        frame_rate=safe_fps,
        track_activation_threshold=0.20,
        minimum_consecutive_frames=2,
        minimum_iou_threshold=0.10,
        high_conf_det_threshold=0.60,
    )


def step_bytetrack(
    tracker: ByteTrackTracker,
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: list[str],
    class_mapper: DynamicClassMapper,
) -> sv.Detections:
    """Run one ByteTrack association step cleanly handling empty detections."""
    if len(boxes) == 0:
        return tracker.update(sv.Detections.empty())

    class_ids = np.array([class_mapper.get_id(lbl) for lbl in labels], dtype=int)
    detections = sv.Detections(
        xyxy=np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
        confidence=np.asarray(scores, dtype=np.float32).reshape(-1),
        class_id=class_ids,
    )
    return tracker.update(detections)


def associate_frame_with_memory(
    tracked: sv.Detections,
    image: Image.Image,
    frame_idx: int,
    registry: ObjectRegistry,
    memory_bank: TrackMemoryBank,
    embedder: DINOv2Embedder,
    class_mapper: DynamicClassMapper,
) -> list[dict[str, Any]]:
    """Resolve ByteTrack detections into persistent global IDs via ObjectRegistry + MemoryBank.

    Two-pass association prevents active-ID collisions:
    Pass 1: Reserve all valid non-stale active `local_id -> global_id` mappings first.
    Pass 2: Re-identify or create new global IDs for remaining detections.
    """
    h_img = image.height
    w_img = image.width
    frame_diag = math.hypot(w_img, h_img)

    raw_items: list[dict[str, Any]] = []
    for i, box in enumerate(tracked.xyxy):
        local_id = (
            int(tracked.tracker_id[i])
            if tracked.tracker_id is not None and tracked.tracker_id[i] is not None
            else -1
        )
        if local_id < 0:
            continue
        class_id = (
            int(tracked.class_id[i])
            if tracked.class_id is not None and tracked.class_id[i] is not None
            else -1
        )
        class_name = class_mapper.get_name(class_id) if class_id >= 0 else "object"
        conf = (
            float(tracked.confidence[i])
            if tracked.confidence is not None and tracked.confidence[i] is not None
            else 0.0
        )
        crop = crop_bbox(image, box)
        emb = embedder.embed_crop(crop) if crop is not None else None

        existing_gid = registry.resolve_bytetrack(
            local_id, frame_idx=frame_idx, max_gap=memory_bank.local_id_max_gap
        )
        # Verify class consistency on retained ByteTrack ID
        if existing_gid is not None:
            trk = memory_bank.tracks.get(existing_gid)
            if trk is not None and trk.class_name != class_name:
                registry.unbind_bytetrack(local_id)
                existing_gid = None

        raw_items.append(
            {
                "local_id": local_id,
                "class_name": class_name,
                "confidence": conf,
                "box": [float(v) for v in box],
                "embedding": emb,
                "existing_gid": existing_gid,
            }
        )

    used_global_ids: set[int] = set()
    resolved_rows: list[dict[str, Any]] = []

    # Pass 1: Lock in valid active ByteTrack -> Global bindings
    for item in raw_items:
        gid = item["existing_gid"]
        if gid is not None and gid in memory_bank.tracks and gid not in used_global_ids:
            used_global_ids.add(gid)
            memory_bank.update_track(
                global_id=gid,
                bbox=item["box"],
                embedding=item["embedding"],
                frame_idx=frame_idx,
                confidence=item["confidence"],
                recovered=False,
            )
            registry.bind_bytetrack(item["local_id"], gid, frame_idx=frame_idx)
            obj = registry.get(gid)
            if obj is not None:
                obj.record_observation(frame_idx, item["confidence"], state="ACTIVE")
                obj.appearance_samples = len(memory_bank.tracks[gid].embeddings)
            item["resolved_gid"] = gid
            item["state"] = "ACTIVE"
        else:
            item["resolved_gid"] = None

    # Pass 2: Re-identify lost/dormant identities or create new global IDs
    for item in raw_items:
        if item["resolved_gid"] is not None:
            resolved_rows.append(item)
            continue

        gid = memory_bank.match_or_confirm_reid(
            local_id=item["local_id"],
            class_name=item["class_name"],
            bbox=item["box"],
            embedding=item["embedding"],
            frame_idx=frame_idx,
            frame_diag=frame_diag,
            used_global_ids=used_global_ids,
        )

        if gid is not None and gid in memory_bank.tracks and gid not in used_global_ids:
            recovered = True
            memory_bank.update_track(
                global_id=gid,
                bbox=item["box"],
                embedding=item["embedding"],
                frame_idx=frame_idx,
                confidence=item["confidence"],
                recovered=True,
            )
            state = "RECOVERED"
        else:
            recovered = False
            obj = registry.create_object(label=item["class_name"], assign_sam2_id=False)
            gid = obj.global_id
            memory_bank.register_track(
                global_id=gid,
                class_name=item["class_name"],
                bbox=item["box"],
                embedding=item["embedding"],
                frame_idx=frame_idx,
                confidence=item["confidence"],
            )
            state = "ACTIVE"

        used_global_ids.add(gid)
        registry.bind_bytetrack(item["local_id"], gid, frame_idx=frame_idx)
        obj = registry.get(gid)
        if obj is not None:
            obj.record_observation(frame_idx, item["confidence"], state=state)
            obj.appearance_samples = len(memory_bank.tracks[gid].embeddings)

        item["resolved_gid"] = gid
        item["state"] = state
        item["recovered"] = recovered
        resolved_rows.append(item)

    memory_bank.mark_unseen(frame_idx, used_global_ids)
    for obj in registry.all_objects():
        if obj.global_id not in used_global_ids and obj.global_id in memory_bank.tracks:
            obj.state = memory_bank.tracks[obj.global_id].state

    return resolved_rows
