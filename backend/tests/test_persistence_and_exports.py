"""Tests for project persistence/resume across restarts, object renaming, and exports."""

from __future__ import annotations

import csv
import io
import json
import time
import zipfile
from contextlib import contextmanager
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


def _make_dual_object_mp4(path: Path, num_frames: int = 6) -> None:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        12.0,
        (320, 240),
    )
    assert writer.isOpened()
    rng = np.random.default_rng(11)
    bg = rng.integers(30, 50, size=(240, 320, 3), dtype=np.uint8)
    try:
        for i in range(num_frames):
            frame = bg.copy()
            cv2.circle(frame, (70 + i * 18, 90), 26, (40, 80, 240), thickness=-1)
            cv2.rectangle(frame, (200 - i * 10, 140), (260 - i * 10, 190), (235, 190, 40), thickness=-1)
            writer.write(frame)
    finally:
        writer.release()


@contextmanager
def _build_client(settings: Settings):
    container = AppContainer(settings=settings)
    app = create_app()
    app.dependency_overrides[get_container] = lambda: container
    try:
        with TestClient(app) as client:
            yield client
    finally:
        container.models.unload_except(keep=set())


@pytest.mark.skipif(
    not CHECKPOINT_PATH.exists(),
    reason="SAM 2.1 Tiny checkpoint required",
)
def test_persistence_resume_rename_and_full_export(tmp_path: Path) -> None:
    settings = Settings(
        data_dir=tmp_path / "data",
        projects_dir=tmp_path / "data" / "projects",
        db_path=tmp_path / "data" / "vista.db",
        checkpoints_dir=REPO_ROOT / "checkpoints",
        sam2_checkpoint=CHECKPOINT_PATH,
    )

    mp4_path = tmp_path / "export_test.mp4"
    _make_dual_object_mp4(mp4_path, num_frames=6)

    # Session 1: Create, upload, segment, propagate, rename object
    with _build_client(settings) as client1:
        pid = client1.post("/api/projects", json={"name": "Export Demo"}).json()["id"]
        with mp4_path.open("rb") as f:
            up = client1.post(
                f"/api/projects/{pid}/upload",
                files={"file": ("export_test.mp4", f, "video/mp4")},
            )
        assert up.status_code == 200

        pt = client1.post(
            f"/api/projects/{pid}/segmentation/points",
            json={
                "frame_idx": 0,
                "label": "unknown",
                "points": [{"x": 70, "y": 90, "label": 1}],
            },
        )
        assert pt.status_code == 200
        gid = pt.json()["global_id"]

        # Rename object label
        ren = client1.patch(
            f"/api/projects/{pid}/segmentation/objects/{gid}",
            json={"label": "basketball"},
        )
        assert ren.status_code == 200
        assert ren.json()["label"] == "basketball"

        prop = client1.post(
            f"/api/projects/{pid}/segmentation/propagate",
            json={"start_frame_idx": 0, "direction": "forward"},
        ).json()
        for _ in range(120):
            st = client1.get(f"/api/projects/{pid}/jobs/{prop['job_id']}").json()
            if st["status"] in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.5)
        assert st["status"] == "completed"

    # Session 2: Fresh AppContainer simulating server restart -> resume & export
    with _build_client(settings) as client2:
        proj = client2.get(f"/api/projects/{pid}").json()
        assert proj["name"] == "Export Demo"
        objs = client2.get(f"/api/projects/{pid}/tracking/objects").json()
        assert len(objs) == 1
        assert objs[0]["label"] == "basketball"

        # Add a second object via box prompt after resuming (verifies prompt replay!)
        box_res = client2.post(
            f"/api/projects/{pid}/segmentation/box",
            json={
                "frame_idx": 0,
                "label": "target_box",
                "box": [200, 140, 260, 190],
            },
        )
        assert box_res.status_code == 200
        assert box_res.json()["global_id"] == 2

        # Run full export
        exp_res = client2.post(
            f"/api/projects/{pid}/export",
            json={
                "include_masks": True,
                "include_boxes": True,
                "include_ids": True,
                "include_labels": True,
                "include_trajectories": True,
                "include_depth": True,
            },
        )
        assert exp_res.status_code == 200
        exp = exp_res.json()
        filenames = {a["filename"]: a for a in exp["artifacts"]}
        expected = {
            "annotated.mp4",
            "masks.zip",
            "trajectories.csv",
            "objects_metadata.json",
            "trajectories_3d.json",
            "project_metadata.json",
        }
        assert expected.issubset(filenames.keys())

        # Verify list_exports
        listed = client2.get(f"/api/projects/{pid}/exports").json()
        assert len(listed) == 1

        # Verify annotated.mp4 plays & matches frame count
        mp4_bytes = client2.get(filenames["annotated.mp4"]["download_url"]).content
        exported_mp4 = tmp_path / "dl.mp4"
        exported_mp4.write_bytes(mp4_bytes)
        cap = cv2.VideoCapture(str(exported_mp4))
        assert cap.isOpened()
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 6
        cap.release()

        # Verify masks.zip
        zip_bytes = client2.get(filenames["masks.zip"]["download_url"]).content
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            names = set(zf.namelist())
            assert "masks_index.json" in names
            assert any(n.startswith("masks/") and n.endswith(".png") for n in names)

        # Verify trajectories.csv
        csv_text = client2.get(filenames["trajectories.csv"]["download_url"]).text
        rows = list(csv.DictReader(io.StringIO(csv_text)))
        assert len(rows) >= 6
        assert {"frame_idx", "global_id", "label", "relative_z", "is_calibrated_metric"}.issubset(
            rows[0].keys()
        )

        # Verify trajectories_3d.json
        t3d = json.loads(client2.get(filenames["trajectories_3d.json"]["download_url"]).text)
        assert t3d["is_calibrated_metric"] is False
        assert len(t3d["objects"]) == 2

        # Verify system unload endpoint
        unload = client2.post("/api/system/unload")
        assert unload.status_code == 200
        assert unload.json()["models"]["sam2"] is False
