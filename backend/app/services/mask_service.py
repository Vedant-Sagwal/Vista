"""Mask persistence and browser-ready PNG rendering helpers."""

from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """Convert `#RRGGBB` string into `(R, G, B)` tuple."""
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return (34, 197, 94)
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def mask_file_path(masks_dir: Path, frame_idx: int, global_id: int) -> Path:
    """Return compressed PNG path for `(frame_idx, global_id)`."""
    return masks_dir / f"{frame_idx:06d}_{global_id}.png"


def save_binary_mask(masks_dir: Path, frame_idx: int, global_id: int, mask_bool: np.ndarray) -> Path:
    """Save boolean `(H, W)` mask as lossless 1-channel binary PNG."""
    masks_dir.mkdir(parents=True, exist_ok=True)
    path = mask_file_path(masks_dir, frame_idx, global_id)
    mask_u8 = (np.asarray(mask_bool, dtype=bool).astype(np.uint8)) * 255
    cv2.imwrite(str(path), mask_u8, [int(cv2.IMWRITE_PNG_COMPRESSION), 6])
    return path


def load_binary_mask(path: Path) -> np.ndarray | None:
    """Load binary mask PNG as boolean `(H, W)` array."""
    if not path.exists():
        return None
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    return img > 127


def decode_mask_base64(mask_png_base64: str) -> np.ndarray:
    """Decode base64-encoded PNG mask string into boolean array."""
    payload = mask_png_base64.split(",")[-1]
    raw = base64.b64decode(payload)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Invalid base64 mask PNG payload.")
    return img > 127


def render_tinted_mask_png_bytes(
    mask_path: Path,
    hex_color: str,
    alpha: int = 135,
) -> bytes | None:
    """Render a binary PNG mask on disk as a tinted RGBA PNG for direct canvas overlay."""
    mask_bool = load_binary_mask(mask_path)
    if mask_bool is None:
        return None
    h, w = mask_bool.shape
    r, g, b = hex_to_rgb(hex_color)
    # OpenCV encodes BGRA -> RGBA PNG
    bgra = np.zeros((h, w, 4), dtype=np.uint8)
    bgra[mask_bool, 0] = b
    bgra[mask_bool, 1] = g
    bgra[mask_bool, 2] = r
    bgra[mask_bool, 3] = int(np.clip(alpha, 0, 255))

    # Crisp 1px contour border at full alpha for sharp visual boundary
    mask_u8 = mask_bool.astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(bgra, contours, -1, (b, g, r, 245), thickness=2)

    ok, encoded = cv2.imencode(".png", bgra)
    if not ok:
        return None
    return encoded.tobytes()
