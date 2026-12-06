"""Standalone Milestone 1 verification tests for DeviceManager and SAM2Engine.

Tests:
1. DeviceManager MPS / CPU verification and memory diagnostics.
2. Mask geometry helpers (`mask_to_bbox_and_area`, `compute_mask_iou`).
3. SAM 2 video session initialization with CPU frame offloading.
4. Positive point prompt, negative point refinement, and box prompt.
5. Multi-object forward and backward propagation on a synthetic moving-object clip.
6. Removing an object mid-session and resetting state.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.core.device_manager import DeviceManager
from app.engines.sam2_engine import (
    SAM2Engine,
    compute_mask_iou,
    mask_to_bbox_and_area,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_PATH = REPO_ROOT / "checkpoints" / "sam2.1_hiera_tiny.pt"


def _create_synthetic_video_frames(
    frames_dir: Path,
    num_frames: int = 10,
    width: int = 320,
    height: int = 240,
) -> tuple[list[tuple[int, int]], list[tuple[int, int, int, int]]]:
    """Create textured background JPEG frames with a moving circle and rectangle.

    Returns ground-truth (cx, cy) circle centers and (x1, y1, x2, y2) rectangles.
    """
    frames_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    base_bg = rng.integers(25, 45, size=(height, width, 3), dtype=np.uint8)

    circle_centers: list[tuple[int, int]] = []
    rect_boxes: list[tuple[int, int, int, int]] = []

    for idx in range(num_frames):
        frame = base_bg.copy()
        # Object 1: bright orange/red circle moving left -> right in upper half
        cx = 60 + idx * 14
        cy = 75
        cv2.circle(frame, (cx, cy), 28, (40, 60, 235), thickness=-1)
        circle_centers.append((cx, cy))

        # Object 2: bright cyan/blue rectangle moving right -> left in lower half
        x1 = 210 - idx * 12
        y1 = 145
        x2 = x1 + 60
        y2 = y1 + 48
        cv2.rectangle(frame, (x1, y1), (x2, y2), (235, 190, 40), thickness=-1)
        rect_boxes.append((x1, y1, x2, y2))

        cv2.imwrite(str(frames_dir / f"{idx:06d}.jpg"), frame)

    return circle_centers, rect_boxes


def test_device_manager_diagnostics() -> None:
    dm = DeviceManager()
    diag = dm.diagnostics_dict()
    assert diag["selected_device"] in {"mps", "cpu"}
    assert diag["torch_version"]
    assert diag["process_peak_rss_mb"] > 0


def test_mask_geometry_helpers() -> None:
    mask = np.zeros((20, 30), dtype=bool)
    mask[5:10, 8:14] = True
    bbox, area, conf = mask_to_bbox_and_area(mask)
    assert bbox == [8.0, 5.0, 14.0, 10.0]
    assert area == 30
    assert conf == 1.0
    assert compute_mask_iou(mask, mask) == pytest.approx(1.0)


@pytest.mark.skipif(
    not CHECKPOINT_PATH.exists(),
    reason="SAM 2.1 Tiny checkpoint not downloaded yet",
)
def test_sam2_multi_object_prompts_and_propagation(tmp_path: Path) -> None:
    frames_dir = tmp_path / "frames"
    circle_centers, rect_boxes = _create_synthetic_video_frames(frames_dir, num_frames=8)

    dm = DeviceManager()
    engine = SAM2Engine(device_manager=dm, checkpoint_path=CHECKPOINT_PATH)
    session = engine.create_session(
        session_id="test_session",
        video_source=frames_dir,
        offload_video_to_cpu=True,
        offload_state_to_cpu=False,
    )

    try:
        assert session.num_frames == 8
        assert session.video_width == 320
        assert session.video_height == 240

        # 1. Positive point prompt for circle (obj_id=1) + negative point on rectangle
        c0_x, c0_y = circle_centers[0]
        r0_x1, r0_y1, r0_x2, r0_y2 = rect_boxes[0]
        res_pt = engine.add_points_or_box(
            session_id="test_session",
            frame_idx=0,
            obj_id=1,
            points=[(c0_x, c0_y), ((r0_x1 + r0_x2) / 2, (r0_y1 + r0_y2) / 2)],
            labels=[1, 0],
        )
        assert 1 in res_pt.objects
        obj1_mask0 = res_pt.objects[1].mask
        assert res_pt.objects[1].area > 400
        assert obj1_mask0[c0_y, c0_x]  # positive point is inside mask
        assert not obj1_mask0[(r0_y1 + r0_y2) // 2, (r0_x1 + r0_x2) // 2]  # negative excluded

        # Ground truth circle mask IoU check on frame 0
        yy, xx = np.ogrid[:240, :320]
        gt_circle0 = (xx - c0_x) ** 2 + (yy - c0_y) ** 2 <= 28 ** 2
        assert compute_mask_iou(obj1_mask0, gt_circle0) > 0.75

        # 2. Bounding-box prompt for rectangle (obj_id=2) on frame 0
        res_box = engine.add_points_or_box(
            session_id="test_session",
            frame_idx=0,
            obj_id=2,
            box=[r0_x1, r0_y1, r0_x2, r0_y2],
        )
        assert {1, 2}.issubset(res_box.objects.keys())
        gt_rect0 = np.zeros((240, 320), dtype=bool)
        gt_rect0[r0_y1:r0_y2, r0_x1:r0_x2] = True
        assert compute_mask_iou(res_box.objects[2].mask, gt_rect0) > 0.75

        # 3. Forward propagation across all 8 frames
        t0 = time.perf_counter()
        forward_results = list(engine.propagate("test_session", start_frame_idx=0, reverse=False))
        elapsed = dm.timed_sync(t0)
        assert len(forward_results) == 8
        assert elapsed > 0

        # Verify tracked masks on final frame match moved positions
        last_frame = forward_results[-1]
        assert last_frame.frame_idx == 7
        c7_x, c7_y = circle_centers[7]
        r7_x1, r7_y1, r7_x2, r7_y2 = rect_boxes[7]
        assert last_frame.objects[1].mask[c7_y, c7_x]
        assert last_frame.objects[2].mask[(r7_y1 + r7_y2) // 2, (r7_x1 + r7_x2) // 2]

        # 4. Backward propagation from frame 5 -> frame 0
        reverse_results = list(
            engine.propagate("test_session", start_frame_idx=5, reverse=True)
        )
        assert [r.frame_idx for r in reverse_results] == [5, 4, 3, 2, 1, 0]

        # 5. Remove object 2 mid-session
        remaining = engine.remove_object("test_session", obj_id=2)
        assert remaining == [1]
    finally:
        engine.close_session("test_session")
        engine.unload()
