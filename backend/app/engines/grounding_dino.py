"""Grounding DINO text-prompted object detection engine for VISTA.

Refactored from `3D_Tracker_Advanced.py` to:
- Load `IDEA-Research/grounding-dino-base` lazily in eval/inference mode.
- Run on Apple Silicon MPS with automatic CPU fallback if an op is unsupported.
- Preserve dynamic user-prompted labels (fixing the hardcoded `class_map` bug).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import torch
from PIL import Image

from app.core.device_manager import DeviceManager

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DetectionCandidate:
    """Single Grounding DINO detection box with cleaned label and confidence."""

    candidate_id: int
    label: str
    confidence: float
    box: list[float]  # [x1, y1, x2, y2] in original frame pixels


def normalize_text_prompt(prompt: str) -> str:
    """Normalize text prompt format expected by Grounding DINO (lowercase, dot-separated)."""
    cleaned = " ".join(prompt.strip().lower().split())
    if not cleaned:
        raise ValueError("Text prompt cannot be empty.")
    if not cleaned.endswith("."):
        cleaned = f"{cleaned}."
    return cleaned


class GroundingDINOEngine:
    """Text-prompt object detector using HuggingFace `IDEA-Research/grounding-dino-base`."""

    def __init__(
        self,
        device_manager: DeviceManager,
        model_id: str = "IDEA-Research/grounding-dino-base",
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

    @property
    def active_device_str(self) -> str:
        return self._active_device.type

    def load(self) -> None:
        """Lazily load Grounding DINO processor and weights in inference-only mode."""
        if self.is_loaded:
            return

        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        start = time.perf_counter()
        target = self.device_manager.device
        logger.info("Loading Grounding DINO (%s) on %s...", self.model_id, target.type)
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        try:
            model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_id).to(target)
            self._active_device = target
        except Exception as exc:
            logger.warning("Grounding DINO failed to move to %s (%s); using CPU.", target.type, exc)
            model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_id).to("cpu")
            self._active_device = torch.device("cpu")

        model.eval()
        self._model = model
        self.device_manager.synchronize()
        self.load_time_sec = round(time.perf_counter() - start, 3)
        logger.info("Grounding DINO loaded in %.3fs on %s.", self.load_time_sec, self._active_device.type)

    def unload(self) -> None:
        """Unload Grounding DINO from unified memory."""
        self._model = None
        self._processor = None
        self.device_manager.empty_cache()

    def detect(
        self,
        image: Image.Image,
        text_prompt: str,
        box_threshold: float = 0.25,
        text_threshold: float = 0.20,
    ) -> tuple[list[DetectionCandidate], str, float]:
        """Run text-prompted detection on a single RGB PIL image.

        Returns `(candidates, normalized_prompt, inference_seconds)`.
        """
        self.load()
        rgb_image = image.convert("RGB")
        prompt_norm = normalize_text_prompt(text_prompt)

        t0 = time.perf_counter()
        inputs = self._processor(
            images=rgb_image,
            text=prompt_norm,
            return_tensors="pt",
        ).to(self._active_device)

        try:
            with self.device_manager.inference_mode():
                outputs = self._model(**inputs)
                if self._active_device.type == "mps":
                    self.device_manager.synchronize()
        except (NotImplementedError, RuntimeError) as exc:
            if self._active_device.type == "mps":
                logger.warning(
                    "Grounding DINO hit MPS error (%s); falling back to CPU cleanly.",
                    exc,
                )
                self._model = self._model.to("cpu")
                self._active_device = torch.device("cpu")
                inputs = {k: v.to("cpu") if hasattr(v, "to") else v for k, v in inputs.items()}
                with self.device_manager.inference_mode():
                    outputs = self._model(**inputs)
            else:
                raise

        results = self._processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[(rgb_image.height, rgb_image.width)],
        )[0]

        elapsed = round(time.perf_counter() - t0, 4)
        boxes = results["boxes"].detach().cpu().numpy()
        scores = results["scores"].detach().cpu().numpy()
        raw_labels = results.get("text_labels", results.get("labels", []))

        candidates: list[DetectionCandidate] = []
        for idx, (box, score, raw_lbl) in enumerate(zip(boxes, scores, raw_labels), start=1):
            label = str(raw_lbl).strip().lower() or "object"
            x1, y1, x2, y2 = [round(float(v), 2) for v in box.tolist()]
            candidates.append(
                DetectionCandidate(
                    candidate_id=idx,
                    label=label,
                    confidence=round(float(score), 4),
                    box=[x1, y1, x2, y2],
                )
            )

        candidates.sort(key=lambda c: c.confidence, reverse=True)
        for idx, cand in enumerate(candidates, start=1):
            candidates[idx - 1] = DetectionCandidate(
                candidate_id=idx,
                label=cand.label,
                confidence=cand.confidence,
                box=cand.box,
            )

        return candidates, prompt_norm, elapsed
