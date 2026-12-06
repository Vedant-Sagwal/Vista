"""Integration tests for FastAPI projects, video upload, frame extraction, and SAM 2 routes."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.dependencies import AppContainer, get_container
from app.main import create_app

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_PATH = REPO_ROOT / "checkpoints" / "sam2.1_hiera_tiny.pt"


def _make_sample_mp4(path: Path, num_frames: int = 6, width: int = 320, height: int = 240) -> None:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        12.0,
        (width, height),
    )
    assert writer.isOpened()
    rng = np.random.default_rng(7)
    bg = rng.integers(30, 50, size=(height, width, 3), dtype=np.uint8)
    try:
        for i in range(num_frames):
            frame = bg.copy()
            cx = 70 + i * 16
            cy = 120
            cv2.circle(frame, (cx, cy), 30, (30, 80, 240), thickness=-1)
            writer.write(frame)
    finally:
        writer.release()


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    settings = Settings(
        data_dir=tmp_path / "data",
        projects_dir=tmp_path / "data" / "projects",
        db_path=tmp_path / "data" / "vista.db",
        checkpoints_dir=REPO_ROOT / "checkpoints",
        sam2_checkpoint=CHECKPOINT_PATH,
    )
    container = AppContainer(settings=settings)
    app = create_app()
    app.dependency_overrides[get_container] = lambda: container
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        container.models.unload_except(keep=set())


def test_project_crud_and_video_upload(client: TestClient, tmp_path: Path) -> None:
    # Health check
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    # Create project
    res = client.post("/api/projects", json={"name": "Basketball Test"})
    assert res.status_code == 201
    proj = res.json()
    pid = proj["id"]
    assert proj["name"] == "Basketball Test"

    # Rename project
    upd = client.patch(f"/api/projects/{pid}", json={"name": "Sheep Clip"})
    assert upd.status_code == 200
    assert upd.json()["name"] == "Sheep Clip"

    # Reject invalid extension
    bad = client.post(
        f"/api/projects/{pid}/upload",
        files={"file": ("notes.txt", b"not a video", "text/plain")},
    )
    assert bad.status_code == 400

    # Upload real MP4
    mp4_path = tmp_path / "sample.mp4"
    _make_sample_mp4(mp4_path, num_frames=6)
    with mp4_path.open("rb") as f:
        up = client.post(
            f"/api/projects/{pid}/upload",
            files={"file": ("sample clip!.mp4", f, "video/mp4")},
        )
    assert up.status_code == 200
    meta = up.json()
    assert meta["has_video"] is True
    assert meta["width"] == 320
    assert meta["height"] == 240
    assert meta["frame_count"] == 6
    assert meta["status"] == "ready"

    # Fetch frame 0 & thumbnail
    f0 = client.get(f"/api/projects/{pid}/frames/0")
    assert f0.status_code == 200
    assert f0.headers["content-type"] == "image/jpeg"

    thumb = client.get(f"/api/projects/{pid}/thumbnail")
    assert thumb.status_code == 200

    # Delete project
    del_res = client.delete(f"/api/projects/{pid}")
    assert del_res.status_code == 200
    assert client.get(f"/api/projects/{pid}").status_code == 404


@pytest.mark.skipif(
    not CHECKPOINT_PATH.exists(),
    reason="SAM 2.1 Tiny checkpoint required",
)
def test_segmentation_points_propagate_and_delete(client: TestClient, tmp_path: Path) -> None:
    pid = client.post("/api/projects", json={"name": "Seg Flow"}).json()["id"]
    mp4_path = tmp_path / "seg.mp4"
    _make_sample_mp4(mp4_path, num_frames=5)
    with mp4_path.open("rb") as f:
        assert client.post(f"/api/projects/{pid}/upload", files={"file": ("seg.mp4", f, "video/mp4")}).status_code == 200

    # Add positive point prompt on frame 0 center of circle (70, 120)
    pt_res = client.post(
        f"/api/projects/{pid}/segmentation/points",
        json={
            "frame_idx": 0,
            "label": "ball",
            "points": [{"x": 70, "y": 120, "label": 1}],
        },
    )
    assert pt_res.status_code == 200
    pt_data = pt_res.json()
    gid = pt_data["global_id"]
    assert pt_data["objects"][0]["area"] > 400

    # Frame annotations & tinted PNG mask
    ann = client.get(f"/api/projects/{pid}/frames/0/annotations")
    assert ann.status_code == 200
    assert ann.json()["objects"][0]["has_mask"] is True
    mask_png = client.get(f"/api/projects/{pid}/masks/0/{gid}.png")
    assert mask_png.status_code == 200
    assert mask_png.headers["content-type"] == "image/png"

    # Propagate forward
    prop = client.post(
        f"/api/projects/{pid}/segmentation/propagate",
        json={"start_frame_idx": 0, "direction": "forward"},
    )
    assert prop.status_code == 200
    job_id = prop.json()["job_id"]

    for _ in range(120):
        st = client.get(f"/api/projects/{pid}/jobs/{job_id}").json()
        if st["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.5)
    assert st["status"] == "completed"

    # Timeline coverage & frame 4 observation
    ann4 = client.get(f"/api/projects/{pid}/frames/4/annotations").json()
    assert len(ann4["objects"]) == 1
    assert ann4["objects"][0]["mask_area"] > 400

    # Delete object
    del_obj = client.delete(f"/api/projects/{pid}/segmentation/objects/{gid}")
    assert del_obj.status_code == 200
    assert client.get(f"/api/projects/{pid}/frames/0/annotations").json()["objects"] == []
