"""Centralized Apple Silicon (MPS) and CPU device manager for VISTA.

Provides:
- Verified MPS availability checks and automatic CPU fallback.
- Safe synchronization for accurate inference timing.
- Unified memory reporting and cache cleanup helpers.
- Strict inference-only context (no training, no CUDA autocast).
"""

from __future__ import annotations

import gc
import logging
import os
import resource
import sys
import time
from dataclasses import dataclass
from typing import Any

import torch

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DeviceDiagnostics:
    """Snapshot of the selected PyTorch compute device and memory state."""

    selected_device: str
    mps_built: bool
    mps_available: bool
    mps_verified: bool
    torch_version: str
    process_peak_rss_mb: float
    mps_current_allocated_mb: float | None = None
    mps_driver_allocated_mb: float | None = None
    mps_recommended_max_mb: float | None = None
    fallback_reason: str | None = None


def _get_peak_rss_mb() -> float:
    """Return process peak resident set size in megabytes."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports kilobytes.
    if sys.platform == "darwin":
        return round(usage / (1024 * 1024), 2)
    return round(usage / 1024, 2)


class DeviceManager:
    """Manages Apple Silicon MPS / CPU execution and memory hygiene."""

    def __init__(self, prefer_mps: bool = True) -> None:
        env_override = os.getenv("VISTA_DEVICE", "").strip().lower()
        if env_override == "cpu":
            prefer_mps = False

        self.mps_built: bool = bool(torch.backends.mps.is_built())
        self.mps_available: bool = bool(torch.backends.mps.is_available())
        self.mps_verified: bool = False
        self.fallback_reason: str | None = None

        if prefer_mps and self.mps_built and self.mps_available:
            ok, reason = self._verify_mps_execution()
            if ok:
                self._device = torch.device("mps")
                self.mps_verified = True
                logger.info("DeviceManager initialized on Apple Silicon MPS.")
            else:
                self._device = torch.device("cpu")
                self.fallback_reason = reason
                logger.warning("MPS verification failed (%s); falling back to CPU.", reason)
        else:
            self._device = torch.device("cpu")
            if not prefer_mps:
                self.fallback_reason = "CPU explicitly requested"
            elif not self.mps_built:
                self.fallback_reason = "PyTorch was not built with MPS support"
            else:
                self.fallback_reason = "MPS device is not available on this host"
            logger.info("DeviceManager initialized on CPU (%s).", self.fallback_reason)

    @staticmethod
    def _verify_mps_execution() -> tuple[bool, str | None]:
        """Run a tiny tensor operation on MPS to confirm runtime execution works."""
        try:
            with torch.inference_mode():
                a = torch.ones((4, 4), dtype=torch.float32, device="mps")
                b = a @ a
                torch.mps.synchronize()
                val = float(b[0, 0].cpu().item())
            if abs(val - 4.0) > 1e-4:
                return False, f"Unexpected MPS sanity check value: {val}"
            return True, None
        except Exception as exc:  # pragma: no cover - hardware dependent
            return False, f"{type(exc).__name__}: {exc}"

    @property
    def device(self) -> torch.device:
        """Primary compute device (`mps` or `cpu`)."""
        return self._device

    @property
    def device_str(self) -> str:
        """String name of the selected device (`mps` or `cpu`)."""
        return self._device.type

    @property
    def is_mps(self) -> bool:
        """True when running on verified Apple Silicon MPS."""
        return self._device.type == "mps"

    def inference_mode(self) -> torch.inference_mode:
        """Return a strict inference-only PyTorch context."""
        return torch.inference_mode()

    def synchronize(self) -> None:
        """Synchronize MPS command queue for accurate timing and memory checks."""
        if self.is_mps and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
            torch.mps.synchronize()

    def empty_cache(self) -> None:
        """Trigger Python GC and release cached MPS memory back to the driver."""
        gc.collect()
        if self.is_mps and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()

    def timed_sync(self, start_time: float) -> float:
        """Synchronize device and return elapsed seconds since `start_time`."""
        self.synchronize()
        return time.perf_counter() - start_time

    def diagnostics(self) -> DeviceDiagnostics:
        """Collect current device and unified memory statistics."""
        mps_current: float | None = None
        mps_driver: float | None = None
        mps_rec: float | None = None

        if self.is_mps and hasattr(torch, "mps"):
            try:
                if hasattr(torch.mps, "current_allocated_memory"):
                    mps_current = round(
                        torch.mps.current_allocated_memory() / (1024 * 1024), 2
                    )
                if hasattr(torch.mps, "driver_allocated_memory"):
                    mps_driver = round(
                        torch.mps.driver_allocated_memory() / (1024 * 1024), 2
                    )
                if hasattr(torch.mps, "recommended_max_memory"):
                    mps_rec = round(
                        torch.mps.recommended_max_memory() / (1024 * 1024), 2
                    )
            except Exception as exc:
                logger.debug("Unable to read MPS memory stats: %s", exc)

        return DeviceDiagnostics(
            selected_device=self.device_str,
            mps_built=self.mps_built,
            mps_available=self.mps_available,
            mps_verified=self.mps_verified,
            torch_version=torch.__version__,
            process_peak_rss_mb=_get_peak_rss_mb(),
            mps_current_allocated_mb=mps_current,
            mps_driver_allocated_mb=mps_driver,
            mps_recommended_max_mb=mps_rec,
            fallback_reason=self.fallback_reason,
        )

    def diagnostics_dict(self) -> dict[str, Any]:
        """Return diagnostics as a plain JSON-serializable dictionary."""
        diag = self.diagnostics()
        return {
            "selected_device": diag.selected_device,
            "mps_built": diag.mps_built,
            "mps_available": diag.mps_available,
            "mps_verified": diag.mps_verified,
            "torch_version": diag.torch_version,
            "process_peak_rss_mb": diag.process_peak_rss_mb,
            "mps_current_allocated_mb": diag.mps_current_allocated_mb,
            "mps_driver_allocated_mb": diag.mps_driver_allocated_mb,
            "mps_recommended_max_mb": diag.mps_recommended_max_mb,
            "fallback_reason": diag.fallback_reason,
        }
