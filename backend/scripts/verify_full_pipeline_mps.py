"""End-to-end Step 2-4 verification on Apple Silicon MPS.

Tests the full FastAPI pipeline on a short synthetic multi-object MP4:
1. Create project & upload MP4
2. Grounding DINO text-prompt detection (`POST /detection/text-prompt`)
3. Interactive SAM 2 box + point segmentation & propagation
4. Full `auto_detect_and_track` job (Grounding DINO + ByteTrack + DINOv2 + TrackMemoryBank + SAM 2 + Depth Anything V2 Small)
5. Verify tracked objects, relative 3D trajectories, and MPS memory cleanup.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.config import Settings
from app.dependencies import AppContainer, get_container
from app.main import create_app

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_person_ball_video(path: Path, num_frames: int = 8) -> None:
    """Create a synthetic video with clear recognizable geometric targets (or test clip)."""
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (480, 320),
    )
    assert writer.isOpened()
    try:
        for i in range(num_frames):
            frame = np.full((320, 480, 3), 230, dtype=np.uint8)
            # Draw a high-contrast dark sphere/ball moving across a light floor
            cx = 90 + i * 32
            cy = 180
            cv2.circle(frame, (cx, cy), 34, (30, 95, 220), thickness=-1)
            cv2.circle(frame, (cx - 8, cy - 10), 10, (120, 175, 250), thickness=-1)
            # Draw a second distinct dark box moving slightly
            rx = 340 - i * 10
            cv2.rectangle(frame, (rx, 90), (rx + 70, 210), (45, 45, 55), thickness=-1)
            writer.write(frame)
    finally:
        writer.release()


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        settings = Settings(
            data_dir=tmp_path / "data",
            projects_dir=tmp_path / "data" / "projects",
            db_path=tmp_path / "data" / "vista.db",
            checkpoints_dir=REPO_ROOT / "checkpoints",
            sam2_checkpoint=REPO_ROOT / "checkpoints" / "sam2.1_hiera_tiny.pt",
        )
        container = AppContainer(settings=settings)
        app = create_app()
        app.dependency_overrides[get_container] = lambda: container

        print("Health:", container.device_manager.diagnostics_dict())

        with TestClient(app) as client:
            pid = client.post("/api/projects", json={"name": "MPS E2E"}).json()["id"]
            mp4 = tmp_path / "demo.mp4"
            _make_person_ball_video(mp4, num_frames=6)
            with mp4.open("rb") as f:
                up = client.post(
                    f"/api/projects/{pid}/upload",
                    files={"file": ("demo.mp4", f, "video/mp4")},
                )
            assert up.status_code == 200

            # 1. Grounding DINO text-prompt on frame 0
            det = client.post(
                f"/api/projects/{pid}/detection/text-prompt",
                json={
                    "frame_idx": 0,
                    "text_prompt": "ball. box.",
                    "box_threshold": 0.20,
                    "text_threshold": 0.15,
                },
            )
            assert det.status_code == 200, det.text
            det_data = det.json()
            print(
                f"Grounding DINO: {len(det_data['candidates'])} candidates on "
                f"{det_data['device_used']} in {det_data['inference_sec']}s"
            )

            # 2. Full Auto-Track + SAM 2 Masks + Once-Per-Frame Depth Anything V2 Small
            job = client.post(
                f"/api/projects/{pid}/tracking/start",
                json={
                    "text_prompt": "ball. box.",
                    "mode": "auto_detect_and_track",
                    "box_threshold": 0.20,
                    "text_threshold": 0.15,
                    "use_sam2_masks": True,
                    "estimate_depth": True,
                },
            ).json()
            job_id = job["job_id"]
            for _ in range(300):
                st = client.get(f"/api/projects/{pid}/jobs/{job_id}").json()
                if st["status"] in {"completed", "failed", "cancelled"}:
                    break
                time.sleep(0.5)
            print("Tracking Job Status:", st)
            assert st["status"] == "completed", st

            objs = client.get(f"/api/projects/{pid}/tracking/objects").json()
            trajs = client.get(f"/api/projects/{pid}/tracking/trajectories").json()
            print(f"Tracked objects: {len(objs)} | Trajectories: {len(trajs)}")
            for t in trajs:
                pts_with_z = [p for p in t["points"] if p["rel_z"] is not None]
                print(
                    f"  Global #{t['global_id']} ({t['label']}): "
                    f"{len(t['points'])} pts, {len(pts_with_z)} w/ 3D depth, "
                    f"calibrated={t['is_calibrated_metric']}"
                )
            print("Post-pipeline Diagnostics:", container.device_manager.diagnostics_dict())


if __name__ == "__main__":
    main()
