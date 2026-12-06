"""Standalone Milestone 1 CLI check for Apple Silicon MPS + SAM 2.1 Tiny."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np

from app.core.device_manager import DeviceManager
from app.engines.sam2_engine import SAM2Engine, compute_mask_iou
from tests.test_sam2_standalone import _create_synthetic_video_frames

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_PATH = REPO_ROOT / "checkpoints" / "sam2.1_hiera_tiny.pt"


def main() -> None:
    dm = DeviceManager()
    print("Initial Device Diagnostics:", dm.diagnostics_dict())

    engine = SAM2Engine(device_manager=dm, checkpoint_path=CHECKPOINT_PATH)
    with tempfile.TemporaryDirectory() as tmp:
        frames_dir = Path(tmp) / "frames"
        circle_centers, rect_boxes = _create_synthetic_video_frames(frames_dir, num_frames=12)

        session = engine.create_session(
            session_id="mps_check",
            video_source=frames_dir,
            offload_video_to_cpu=True,
            offload_state_to_cpu=False,
        )
        print(f"SAM 2 load time: {engine.load_time_sec}s")

        c0_x, c0_y = circle_centers[0]
        r0_x1, r0_y1, r0_x2, r0_y2 = rect_boxes[0]

        t_prompt = time.perf_counter()
        res1 = engine.add_points_or_box(
            session_id="mps_check",
            frame_idx=0,
            obj_id=1,
            points=[(c0_x, c0_y)],
            labels=[1],
        )
        res2 = engine.add_points_or_box(
            session_id="mps_check",
            frame_idx=0,
            obj_id=2,
            box=[r0_x1, r0_y1, r0_x2, r0_y2],
        )
        prompt_sec = dm.timed_sync(t_prompt)

        yy, xx = np.ogrid[:240, :320]
        gt_circle0 = (xx - c0_x) ** 2 + (yy - c0_y) ** 2 <= 28 ** 2
        gt_rect0 = np.zeros((240, 320), dtype=bool)
        gt_rect0[r0_y1:r0_y2, r0_x1:r0_x2] = True

        print(
            f"Frame 0 prompt time: {prompt_sec:.3f}s | "
            f"Circle IoU={compute_mask_iou(res1.objects[1].mask, gt_circle0):.3f} | "
            f"Rect IoU={compute_mask_iou(res2.objects[2].mask, gt_rect0):.3f}"
        )

        t_prop = time.perf_counter()
        propagated = list(engine.propagate("mps_check", start_frame_idx=0, reverse=False))
        prop_sec = dm.timed_sync(t_prop)
        fps = len(propagated) / prop_sec if prop_sec > 0 else 0.0
        print(
            f"Propagated {len(propagated)} frames (2 objects) in {prop_sec:.3f}s "
            f"({fps:.2f} FPS)"
        )
        print("Post-propagation Diagnostics:", dm.diagnostics_dict())

        engine.close_session("mps_check")
        engine.unload()


if __name__ == "__main__":
    main()
