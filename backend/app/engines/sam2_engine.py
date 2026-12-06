"""SAM 2 Video Segmentation Engine for VISTA.

Wraps official `sam2==1.1.0` (`SAM2VideoPredictor`) for:
- Lazy, single-instance model loading on Apple Silicon MPS (with CPU fallback).
- Per-session inference state management with CPU video/state offloading
  for 8 GB unified memory safety.
- Interactive positive/negative point prompts, bounding-box prompts, mask prompts,
  object removal, prompt clearing, and forward/backward video propagation.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch

from app.core.device_manager import DeviceManager

logger = logging.getLogger(__name__)

DEFAULT_SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"


@dataclass
class ObjectMaskResult:
    """Segmentation output for one object on a single frame."""

    obj_id: int
    mask: np.ndarray  # bool array of shape (H, W)
    bbox: list[float] | None  # [x1, y1, x2, y2] in original frame pixels
    area: int
    confidence: float  # Mean sigmoid probability inside mask (0.0 if empty)


@dataclass
class FrameSegmentationResult:
    """All object masks produced for a single video frame."""

    frame_idx: int
    objects: dict[int, ObjectMaskResult] = field(default_factory=dict)


@dataclass
class SAM2Session:
    """Holds per-project/session SAM 2 inference state and video metadata."""

    session_id: str
    video_source: str
    inference_state: dict[str, Any]
    num_frames: int
    video_width: int
    video_height: int
    created_at: float = field(default_factory=time.time)


def mask_to_bbox_and_area(
    mask_bool: np.ndarray,
    logits_2d: np.ndarray | None = None,
) -> tuple[list[float] | None, int, float]:
    """Compute tight XYXY bounding box, pixel area, and mean sigmoid confidence."""
    ys, xs = np.where(mask_bool)
    area = int(ys.size)
    if area == 0:
        return None, 0, 0.0

    x1 = float(xs.min())
    y1 = float(ys.min())
    x2 = float(xs.max() + 1)
    y2 = float(ys.max() + 1)

    confidence = 1.0
    if logits_2d is not None:
        pos_logits = logits_2d[mask_bool]
        probs = 1.0 / (1.0 + np.exp(-np.clip(pos_logits, -20.0, 20.0)))
        confidence = float(np.mean(probs))

    return [x1, y1, x2, y2], area, round(confidence, 4)


def compute_mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute Intersection-over-Union between two boolean masks."""
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    intersection = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    return float(intersection / union)


def _install_mps_hieradet_patch() -> None:
    """Fix PyTorch MPS MaxPool2d stride bug on non-contiguous `torch.unbind` views.

    In `sam2.modeling.backbones.hieradet`, `q, k, v = torch.unbind(qkv, 2)` produces
    a non-contiguous view passed into `do_pool` -> `permute(0, 3, 1, 2)` -> `MaxPool2d`.
    On PyTorch 2.7.1 MPS, `MaxPool2d` reads incorrect strides unless `.contiguous()`
    is called first. Patching at load time preserves `site-packages` cleanly.
    """
    import sam2.modeling.backbones.hieradet as hieradet_mod

    if getattr(hieradet_mod.do_pool, "_vista_mps_patched", False):
        return

    def _mps_safe_do_pool(
        x: torch.Tensor,
        pool: torch.nn.Module,
        norm: torch.nn.Module | None = None,
    ) -> torch.Tensor:
        if pool is None:
            return x
        x = x.permute(0, 3, 1, 2).contiguous()
        x = pool(x)
        x = x.permute(0, 2, 3, 1)
        if norm is not None:
            x = norm(x)
        return x

    _mps_safe_do_pool._vista_mps_patched = True  # type: ignore[attr-defined]
    hieradet_mod.do_pool = _mps_safe_do_pool


def _install_mps_attention_dtype_patch() -> None:
    """Fix mixed float32/bfloat16 SDPA and large memory-attention OOMs on MPS.

    1. `sam2_video_predictor.py` casts `maskmem_features` to `bfloat16`. Aligning
       `k`/`v` dtypes with `q` avoids mixed-dtype SDPA errors on MPS.
    2. Memory attention queries `(B, H, 4096, C)` against up to `7 * 4096` memory
       tokens. Chunking `q` along sequence length cuts peak MPS attention buffer
       allocation by 4x with identical math, preventing 8 GB unified memory thrashing.
    """
    import sam2.modeling.sam.transformer as transformer_mod

    if not getattr(transformer_mod.F.scaled_dot_product_attention, "_vista_mps_chunked", False):
        orig_sdpa = transformer_mod.F.scaled_dot_product_attention

        def _chunked_mps_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
            if (
                q.device.type == "mps"
                and attn_mask is None
                and not is_causal
                and q.size(-2) > 1024
                and k.size(-2) > 4096
            ):
                chunks = [
                    orig_sdpa(
                        q[:, :, start : start + 1024, :],
                        k,
                        v,
                        dropout_p=dropout_p,
                        **kwargs,
                    )
                    for start in range(0, q.size(-2), 1024)
                ]
                return torch.cat(chunks, dim=-2)
            return orig_sdpa(
                q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kwargs
            )

        _chunked_mps_sdpa._vista_mps_chunked = True  # type: ignore[attr-defined]
        transformer_mod.F.scaled_dot_product_attention = _chunked_mps_sdpa

    for cls in (transformer_mod.Attention, transformer_mod.RoPEAttention):
        if getattr(cls.forward, "_vista_mps_dtype_patched", False):
            continue
        orig_forward = cls.forward

        def _make_safe_forward(fn):
            def _safe_forward(self, q, k, v, *args, **kwargs):
                if k.dtype != q.dtype:
                    k = k.to(q.dtype)
                if v.dtype != q.dtype:
                    v = v.to(q.dtype)
                return fn(self, q, k, v, *args, **kwargs)

            _safe_forward._vista_mps_dtype_patched = True  # type: ignore[attr-defined]
            return _safe_forward

        cls.forward = _make_safe_forward(orig_forward)  # type: ignore[method-assign]


class SAM2Engine:
    """Dedicated SAM 2 video predictor manager for Apple Silicon MPS & CPU."""

    def __init__(
        self,
        device_manager: DeviceManager,
        checkpoint_path: str | Path,
        config_file: str = DEFAULT_SAM2_CONFIG,
    ) -> None:
        self.device_manager = device_manager
        self.checkpoint_path = Path(checkpoint_path)
        self.config_file = config_file
        self._predictor: Any = None
        self._sessions: dict[str, SAM2Session] = {}
        self.load_time_sec: float | None = None

    @property
    def is_loaded(self) -> bool:
        """Return True when the SAM 2 video predictor is loaded in memory."""
        return self._predictor is not None

    def load(self) -> Any:
        """Lazily build and load the SAM 2 video predictor once."""
        if self._predictor is not None:
            return self._predictor

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"SAM 2 checkpoint not found at {self.checkpoint_path}. "
                "Download sam2.1_hiera_tiny.pt into checkpoints/ first."
            )

        from sam2.build_sam import build_sam2_video_predictor

        if self.device_manager.is_mps:
            _install_mps_hieradet_patch()
            _install_mps_attention_dtype_patch()

        start = time.perf_counter()
        logger.info(
            "Loading SAM 2 predictor (config=%s, ckpt=%s, device=%s)...",
            self.config_file,
            self.checkpoint_path,
            self.device_manager.device_str,
        )
        predictor = build_sam2_video_predictor(
            config_file=self.config_file,
            ckpt_path=str(self.checkpoint_path),
            device=self.device_manager.device,
            mode="eval",
            apply_postprocessing=False,
            vos_optimized=False,
        )
        predictor.eval()
        self.device_manager.synchronize()
        self.load_time_sec = round(time.perf_counter() - start, 3)
        self._predictor = predictor
        logger.info("SAM 2 loaded in %.3fs on %s.", self.load_time_sec, self.device_manager.device_str)
        return self._predictor

    def unload(self) -> None:
        """Release predictor and all cached session states from memory."""
        self._sessions.clear()
        self._predictor = None
        self.device_manager.empty_cache()

    def create_session(
        self,
        session_id: str,
        video_source: str | Path,
        offload_video_to_cpu: bool = True,
        offload_state_to_cpu: bool = False,
    ) -> SAM2Session:
        """Initialize a SAM 2 video inference state for a JPEG frame directory or video.

        Note: `offload_video_to_cpu=True` keeps raw frame tensors off MPS unified memory,
        while `offload_state_to_cpu=False` avoids PyTorch MPS `to('cpu', non_blocking=True)`
        read-before-write races in `sam2` state offloading.
        """
        predictor = self.load()
        source_str = str(video_source)

        with self.device_manager.inference_mode():
            inference_state = predictor.init_state(
                video_path=source_str,
                offload_video_to_cpu=offload_video_to_cpu,
                offload_state_to_cpu=offload_state_to_cpu,
                async_loading_frames=False,
            )

        session = SAM2Session(
            session_id=session_id,
            video_source=source_str,
            inference_state=inference_state,
            num_frames=int(inference_state["num_frames"]),
            video_width=int(inference_state["video_width"]),
            video_height=int(inference_state["video_height"]),
        )
        self._sessions[session_id] = session
        logger.info(
            "Initialized SAM 2 session '%s' (%d frames, %dx%d, offload_video=%s, offload_state=%s).",
            session_id,
            session.num_frames,
            session.video_width,
            session.video_height,
            offload_video_to_cpu,
            offload_state_to_cpu,
        )
        return session

    def get_session(self, session_id: str) -> SAM2Session:
        """Fetch an active SAM 2 session or raise KeyError."""
        if session_id not in self._sessions:
            raise KeyError(f"SAM 2 session '{session_id}' is not initialized.")
        return self._sessions[session_id]

    def has_session(self, session_id: str) -> bool:
        """Check whether `session_id` currently has an initialized state."""
        return session_id in self._sessions

    def close_session(self, session_id: str) -> None:
        """Delete a session's inference state and release MPS cache."""
        if session_id in self._sessions:
            del self._sessions[session_id]
            self.device_manager.empty_cache()

    def reset_session(self, session_id: str) -> None:
        """Clear all prompts and masks inside an existing session without reloading frames."""
        session = self.get_session(session_id)
        predictor = self.load()
        with self.device_manager.inference_mode():
            predictor.reset_state(session.inference_state)

    def add_points_or_box(
        self,
        session_id: str,
        frame_idx: int,
        obj_id: int,
        points: list[tuple[float, float]] | np.ndarray | None = None,
        labels: list[int] | np.ndarray | None = None,
        box: list[float] | np.ndarray | None = None,
        clear_old_points: bool = True,
    ) -> FrameSegmentationResult:
        """Add positive/negative points and/or a XYXY box prompt on a frame."""
        session = self.get_session(session_id)
        predictor = self.load()

        points_arr: np.ndarray | None = None
        labels_arr: np.ndarray | None = None
        box_arr: np.ndarray | None = None

        if points is not None and len(points) > 0:
            points_arr = np.asarray(points, dtype=np.float32).reshape(-1, 2)
            if labels is None:
                labels_arr = np.ones((len(points_arr),), dtype=np.int32)
            else:
                labels_arr = np.asarray(labels, dtype=np.int32).reshape(-1)
                if len(labels_arr) != len(points_arr):
                    raise ValueError("`labels` length must match `points` length.")

        if box is not None:
            box_arr = np.asarray(box, dtype=np.float32).reshape(4)

        if points_arr is None and box_arr is None:
            raise ValueError("Provide at least one point prompt or a bounding box.")

        with self.device_manager.inference_mode():
            out_frame_idx, obj_ids, video_res_masks = predictor.add_new_points_or_box(
                inference_state=session.inference_state,
                frame_idx=frame_idx,
                obj_id=obj_id,
                points=points_arr,
                labels=labels_arr,
                clear_old_points=clear_old_points,
                normalize_coords=True,
                box=box_arr,
            )
            self.device_manager.synchronize()

        return self._decode_masks(int(out_frame_idx), obj_ids, video_res_masks)

    def add_mask(
        self,
        session_id: str,
        frame_idx: int,
        obj_id: int,
        mask: np.ndarray,
    ) -> FrameSegmentationResult:
        """Supply an explicit binary mask prompt for `obj_id` on `frame_idx`."""
        session = self.get_session(session_id)
        predictor = self.load()
        mask_tensor = torch.as_tensor(np.asarray(mask, dtype=bool))

        with self.device_manager.inference_mode():
            out_frame_idx, obj_ids, video_res_masks = predictor.add_new_mask(
                inference_state=session.inference_state,
                frame_idx=frame_idx,
                obj_id=obj_id,
                mask=mask_tensor,
            )
            self.device_manager.synchronize()

        return self._decode_masks(int(out_frame_idx), obj_ids, video_res_masks)

    def clear_prompts_in_frame(
        self,
        session_id: str,
        frame_idx: int,
        obj_id: int,
    ) -> FrameSegmentationResult:
        """Clear all prompts for `obj_id` on `frame_idx`."""
        session = self.get_session(session_id)
        predictor = self.load()
        with self.device_manager.inference_mode():
            out_frame_idx, obj_ids, video_res_masks = predictor.clear_all_prompts_in_frame(
                inference_state=session.inference_state,
                frame_idx=frame_idx,
                obj_id=obj_id,
                need_output=True,
            )
            self.device_manager.synchronize()
        return self._decode_masks(int(out_frame_idx), obj_ids, video_res_masks)

    def remove_object(self, session_id: str, obj_id: int) -> list[int]:
        """Remove an object ID from the active SAM 2 session."""
        session = self.get_session(session_id)
        predictor = self.load()
        with self.device_manager.inference_mode():
            remaining_obj_ids, _ = predictor.remove_object(
                inference_state=session.inference_state,
                obj_id=obj_id,
                strict=False,
                need_output=False,
            )
            self.device_manager.synchronize()
        return [int(oid) for oid in remaining_obj_ids]

    def propagate(
        self,
        session_id: str,
        start_frame_idx: int | None = None,
        max_frame_num_to_track: int | None = None,
        reverse: bool = False,
        mps_cache_clear_interval: int = 1,
    ) -> Iterator[FrameSegmentationResult]:
        """Propagate masks forward (reverse=False) or backward (reverse=True)."""
        session = self.get_session(session_id)
        predictor = self.load()

        with self.device_manager.inference_mode():
            for step, (out_frame_idx, obj_ids, video_res_masks) in enumerate(
                predictor.propagate_in_video(
                    inference_state=session.inference_state,
                    start_frame_idx=start_frame_idx,
                    max_frame_num_to_track=max_frame_num_to_track,
                    reverse=reverse,
                ),
                start=1,
            ):
                yield self._decode_masks(int(out_frame_idx), obj_ids, video_res_masks)
                if (
                    self.device_manager.is_mps
                    and mps_cache_clear_interval > 0
                    and step % mps_cache_clear_interval == 0
                ):
                    self.device_manager.empty_cache()

        if self.device_manager.is_mps:
            self.device_manager.empty_cache()

    def _decode_masks(
        self,
        frame_idx: int,
        obj_ids: list[int],
        video_res_masks: torch.Tensor,
    ) -> FrameSegmentationResult:
        """Convert SAM 2 `(N, 1, H, W)` mask logits tensor into CPU `ObjectMaskResult`s."""
        logits_np = video_res_masks.detach().to("cpu", dtype=torch.float32).numpy()
        objects: dict[int, ObjectMaskResult] = {}

        for idx, raw_oid in enumerate(obj_ids):
            oid = int(raw_oid)
            logits_2d = logits_np[idx, 0]
            mask_bool = logits_2d > 0.0
            bbox, area, confidence = mask_to_bbox_and_area(mask_bool, logits_2d)
            objects[oid] = ObjectMaskResult(
                obj_id=oid,
                mask=mask_bool,
                bbox=bbox,
                area=area,
                confidence=confidence,
            )

        return FrameSegmentationResult(frame_idx=frame_idx, objects=objects)
