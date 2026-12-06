"""Depth Anything V2 Small engine for once-per-frame relative 3D trajectories.

Fixes two critical issues from `3D_Tracker_Advanced.py`:
1. Computes the depth map ONCE per frame and reuses it across every object in
   that frame (instead of re-running depth inference inside the object loop).
2. Uses raw `predicted_depth` from `AutoModelForDepthEstimation` rather than
   HF pipeline's per-frame `0..255` uint8 rescaling, and samples median depth
   inside the SAM 2 segmentation mask when available.

Important: Monocular depth estimates are relative and uncalibrated (`is_calibrated_metric=False`).
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from app.core.device_manager import DeviceManager

logger = logging.getLogger(__name__)


def pixel_to_relative_3d(
    u: float,
    v: float,
    z_rel: float,
    frame_width: int,
    frame_height: int,
) -> tuple[float, float, float]:
    """Project image pixel `(u, v)` and relative depth `z_rel` using placeholder intrinsics."""
    fx = fy = float(max(1, frame_width))
    cx = frame_width / 2.0
    cy = frame_height / 2.0
    x = (u - cx) * z_rel / fx
    y = (v - cy) * z_rel / fy
    return round(float(x), 4), round(float(y), 4), round(float(z_rel), 4)


class DepthEngine:
    """Relative depth estimator using `depth-anything/Depth-Anything-V2-Small-hf`."""

    def __init__(
        self,
        device_manager: DeviceManager,
        model_id: str = "depth-anything/Depth-Anything-V2-Small-hf",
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
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        start = time.perf_counter()
        target = self.device_manager.device
        logger.info("Loading Depth Anything V2 Small (%s) on %s...", self.model_id, target.type)
        self._processor = AutoImageProcessor.from_pretrained(self.model_id)
        try:
            model = AutoModelForDepthEstimation.from_pretrained(self.model_id).to(target)
            self._active_device = target
        except Exception as exc:
            logger.warning("Depth Anything V2 failed on %s (%s); using CPU.", target.type, exc)
            model = AutoModelForDepthEstimation.from_pretrained(self.model_id).to("cpu")
            self._active_device = torch.device("cpu")
        model.eval()
        self._model = model
        self.device_manager.synchronize()
        self.load_time_sec = round(time.perf_counter() - start, 3)

    def unload(self) -> None:
        self._model = None
        self._processor = None
        self.device_manager.empty_cache()

    def estimate_depth_map(self, image: Image.Image) -> np.ndarray:
        """Compute ONE relative depth map `(H, W)` float32 for the given RGB image.

        Depth Anything V2 predicts relative inverse depth (higher = closer).
        We convert raw disparity `d` to positive relative distance `10.0 / max(d, 0.1)`
        so larger `z_rel` consistently means farther away in camera-space visualization,
        without per-frame `0..255` contrast stretching. All values remain uncalibrated.
        """
        self.load()
        rgb = image.convert("RGB")
        inputs = self._processor(images=rgb, return_tensors="pt").to(self._active_device)

        try:
            with self.device_manager.inference_mode():
                outputs = self._model(**inputs)
                predicted = outputs.predicted_depth
                if self._active_device.type == "mps":
                    self.device_manager.synchronize()
        except (NotImplementedError, RuntimeError) as exc:
            if self._active_device.type == "mps":
                logger.warning("Depth Anything V2 hit MPS error (%s); using CPU.", exc)
                self._model = self._model.to("cpu")
                self._active_device = torch.device("cpu")
                inputs = {k: v.to("cpu") if hasattr(v, "to") else v for k, v in inputs.items()}
                with self.device_manager.inference_mode():
                    predicted = self._model(**inputs).predicted_depth
            else:
                raise

        resized = F.interpolate(
            predicted.unsqueeze(1),
            size=(rgb.height, rgb.width),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0).squeeze(0)

        disparity = resized.detach().cpu().numpy().astype(np.float32)
        disparity_clamped = np.maximum(disparity, 0.1)
        rel_depth = 10.0 / disparity_clamped
        return rel_depth.astype(np.float32)

    @staticmethod
    def extract_object_3d(
        depth_map: np.ndarray,
        bbox: list[float] | None,
        mask: np.ndarray | None = None,
    ) -> tuple[float, float, float] | None:
        """Sample median depth inside `mask` (preferred) or `bbox` and return relative `(x, y, z)`."""
        h, w = depth_map.shape[:2]

        if mask is not None and mask.shape == (h, w) and np.any(mask):
            ys, xs = np.where(mask)
            z_rel = float(np.median(depth_map[ys, xs]))
            u = float(np.mean(xs))
            v = float(np.mean(ys))
            return pixel_to_relative_3d(u, v, z_rel, w, h)

        if bbox is None:
            return None

        x1, y1, x2, y2 = [int(round(float(val))) for val in bbox]
        x1 = int(np.clip(x1, 0, max(0, w - 1)))
        x2 = int(np.clip(x2, x1 + 1, w))
        y1 = int(np.clip(y1, 0, max(0, h - 1)))
        y2 = int(np.clip(y2, y1 + 1, h))
        region = depth_map[y1:y2, x1:x2]
        if region.size == 0:
            return None
        z_rel = float(np.median(region))
        u = (x1 + x2) / 2.0
        v = (y1 + y2) / 2.0
        return pixel_to_relative_3d(u, v, z_rel, w, h)
