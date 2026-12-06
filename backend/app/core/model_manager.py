"""Centralized ModelManager for lazy loading, memory hygiene, and inference locking.

Designed for 8 GB unified memory on Apple Silicon:
- Loads each model lazily on first request.
- Serializes heavy inference with a single lock to prevent concurrent OOM.
- Supports explicit unloading of idle models to stay inside MPS memory limits.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from app.config import Settings
from app.core.device_manager import DeviceManager
from app.engines.sam2_engine import SAM2Engine

logger = logging.getLogger(__name__)


class ModelManager:
    """Coordinates all pretrained inference engines and shared device lock."""

    def __init__(self, settings: Settings, device_manager: DeviceManager) -> None:
        self.settings = settings
        self.device_manager = device_manager
        self._inference_lock = asyncio.Lock()

        self._sam2: SAM2Engine | None = None
        self._grounding_dino: Any = None
        self._dinov2: Any = None
        self._depth: Any = None

    @asynccontextmanager
    async def inference_guard(self, label: str = "inference") -> AsyncIterator[None]:
        """Serialize heavy GPU/MPS operations across HTTP requests."""
        logger.debug("Acquiring inference lock for %s", label)
        async with self._inference_lock:
            yield

    @property
    def sam2(self) -> SAM2Engine:
        """Return SAM2Engine instance (predictor loads lazily on first session/call)."""
        if self._sam2 is None:
            self._sam2 = SAM2Engine(
                device_manager=self.device_manager,
                checkpoint_path=self.settings.sam2_checkpoint,
                config_file=self.settings.sam2_config,
            )
        return self._sam2

    @property
    def grounding_dino(self) -> Any:
        """Return GroundingDINOEngine instance (weights load lazily on first prompt)."""
        if self._grounding_dino is None:
            from app.engines.grounding_dino import GroundingDINOEngine

            self._grounding_dino = GroundingDINOEngine(
                device_manager=self.device_manager,
                model_id=self.settings.grounding_dino_model_id,
            )
        return self._grounding_dino

    @property
    def dinov2(self) -> Any:
        """Return DINOv2Embedder instance (weights load lazily on first tracking run)."""
        if self._dinov2 is None:
            from app.engines.tracker import DINOv2Embedder

            self._dinov2 = DINOv2Embedder(
                device_manager=self.device_manager,
                model_id=self.settings.dinov2_model_id,
            )
        return self._dinov2

    @property
    def depth(self) -> Any:
        """Return DepthEngine instance (weights load lazily on first depth run)."""
        if self._depth is None:
            from app.engines.depth_engine import DepthEngine

            self._depth = DepthEngine(
                device_manager=self.device_manager,
                model_id=self.settings.depth_model_id,
            )
        return self._depth

    def unload_except(self, keep: set[str] | None = None) -> None:
        """Unload heavy models not in `keep` to keep unified memory under budget."""
        keep = keep or set()
        if "sam2" not in keep and self._sam2 is not None and self._sam2.is_loaded:
            logger.info("Unloading SAM 2 to free MPS unified memory.")
            self._sam2.unload()
        if "grounding_dino" not in keep and self._grounding_dino is not None and self._grounding_dino.is_loaded:
            logger.info("Unloading Grounding DINO to free MPS unified memory.")
            self._grounding_dino.unload()
        if "dinov2" not in keep and self._dinov2 is not None and self._dinov2.is_loaded:
            logger.info("Unloading DINOv2 to free MPS unified memory.")
            self._dinov2.unload()
        if "depth" not in keep and self._depth is not None and self._depth.is_loaded:
            logger.info("Unloading Depth Anything V2 to free MPS unified memory.")
            self._depth.unload()
        self.device_manager.empty_cache()

    def status(self) -> dict[str, Any]:
        """Return loaded status of every engine plus device diagnostics."""
        return {
            "device": self.device_manager.diagnostics_dict(),
            "models": {
                "sam2": self._sam2 is not None and self._sam2.is_loaded,
                "grounding_dino": (
                    self._grounding_dino is not None and self._grounding_dino.is_loaded
                ),
                "dinov2": self._dinov2 is not None and self._dinov2.is_loaded,
                "depth_anything_v2": self._depth is not None and self._depth.is_loaded,
            },
        }
