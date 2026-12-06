"""Milestone 9 Benchmark & Validation Runner for VISTA on Apple Silicon MPS.

Runs real end-to-end inference (no mocks) on any MP4 video (defaulting to a
reproducible multi-object occlusion clip in `test_videos/occlusion_reid_clip.mp4`)
and reports measured timings, FPS, memory usage, and tracking metrics.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from app.config import Settings
from app.core.object_registry import ObjectRegistry
from app.db.models import ExportRequest
from app.dependencies import AppContainer
from app.engines.tracker import (
    DynamicClassMapper,
    TrackMemoryBank,
    associate_frame_with_memory,
    create_bytetrack,
    step_bytetrack,
)
from app.services.video_service import (
    ensure_project_dirs,
    extract_frames_and_metadata,
    get_frame_path,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def generate_occlusion_test_clip(path: Path, num_frames: int = 20) -> Path:
    """Create a reproducible 20-frame 480x320 clip with temporary occlusion."""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        15.0,
        (480, 320),
    )
    assert writer.isOpened()
    try:
        for f in range(num_frames):
            frame = np.full((320, 480, 3), 232, dtype=np.uint8)
            # Object A: orange ball passing behind a gray pillar during frames 8..11
            ball_x = 60 + f * 18
            cv2.circle(frame, (ball_x, 195), 26, (25, 100, 235), thickness=-1)
            cv2.circle(frame, (ball_x - 6, 188), 8, (110, 175, 250), thickness=-1)

            # Static vertical occluder bar in middle-bottom (x=200..255)
            cv2.rectangle(frame, (200, 130), (255, 260), (140, 140, 145), thickness=-1)

            # Object B: dark box moving steadily in upper region
            box_x = 340 - f * 8
            cv2.rectangle(frame, (box_x, 45), (box_x + 65, 115), (40, 45, 55), thickness=-1)
            writer.write(frame)
    finally:
        writer.release()
    return path


def run_benchmark(video_path: Path, text_prompt: str) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        settings = Settings(
            data_dir=tmp_path / "data",
            projects_dir=tmp_path / "data" / "projects",
            db_path=tmp_path / "data" / "vista.db",
            checkpoints_dir=REPO_ROOT / "checkpoints",
            sam2_checkpoint=REPO_ROOT / "checkpoints" / "sam2.1_hiera_tiny.pt",
        )
        c = AppContainer(settings=settings)
        pid = "bench_proj"
        c.repo.create_project(pid, video_path.name)
        dirs = ensure_project_dirs(settings, pid)

        # 1. Frame extraction benchmark
        t0 = time.perf_counter()
        meta = extract_frames_and_metadata(
            video_path=video_path,
            frames_dir=dirs["frames"],
            thumbnail_path=dirs["root"] / "thumbnail.jpg",
        )
        extract_sec = round(time.perf_counter() - t0, 3)
        c.repo.update_project(
            pid,
            video_filename=video_path.name,
            video_path=str(video_path),
            thumbnail_path=str(meta.thumbnail_path),
            width=meta.width,
            height=meta.height,
            fps=meta.fps,
            frame_count=meta.frame_count,
            duration_sec=meta.duration_sec,
            status="ready",
        )

        # 2. Grounding DINO + ByteTrack + DINOv2 + TrackMemoryBank
        c.models.unload_except(keep=set())
        c.models.grounding_dino.load()
        gd_load_sec = c.models.grounding_dino.load_time_sec
        c.models.dinov2.load()
        dino_load_sec = c.models.dinov2.load_time_sec

        bt = create_bytetrack(fps=meta.fps)
        mapper = DynamicClassMapper()
        bank = TrackMemoryBank()
        reg = ObjectRegistry()

        det_total_sec = 0.0
        track_total_sec = 0.0
        seed_boxes: dict[int, tuple[int, list[float]]] = {}
        reid_recoveries = 0

        for f_idx in range(meta.frame_count):
            with Image.open(get_frame_path(dirs["frames"], f_idx)) as raw:
                img = raw.convert("RGB")

            cands, _, det_sec = c.models.grounding_dino.detect(
                img, text_prompt=text_prompt, box_threshold=0.20, text_threshold=0.15
            )
            det_total_sec += det_sec

            t_trk = time.perf_counter()
            if cands:
                boxes = np.array([x.box for x in cands], dtype=np.float32)
                scores = np.array([x.confidence for x in cands], dtype=np.float32)
                labels = [x.label for x in cands]
            else:
                boxes = np.empty((0, 4), dtype=np.float32)
                scores = np.empty((0,), dtype=np.float32)
                labels = []

            tracked = step_bytetrack(bt, boxes, scores, labels, mapper)
            resolved = associate_frame_with_memory(
                tracked=tracked,
                image=img,
                frame_idx=f_idx,
                registry=reg,
                memory_bank=bank,
                embedder=c.models.dinov2,
                class_mapper=mapper,
            )
            c.device_manager.synchronize()
            track_total_sec += time.perf_counter() - t_trk

            for item in resolved:
                gid = int(item["resolved_gid"])
                if item.get("recovered"):
                    reid_recoveries += 1
                if gid not in seed_boxes:
                    seed_boxes[gid] = (f_idx, item["box"])
                c.repo.upsert_observation(
                    project_id=pid,
                    frame_idx=f_idx,
                    global_id=gid,
                    bbox=item["box"],
                    confidence=float(item["confidence"]),
                    state=str(item["state"]),
                )
            for obj in reg.all_objects():
                c.sessions.sync_object_to_db(pid, obj)

        stage1_diag = c.device_manager.diagnostics_dict()

        # 3. SAM 2 load & propagation benchmark
        c.models.unload_except(keep=set())
        c.sessions._registries[pid] = reg
        c.sessions.ensure_sam2_session(pid, replay_prompts=False)
        sam2_load_sec = c.models.sam2.load_time_sec

        sam2_prop_sec = 0.0
        if seed_boxes:
            for gid, (sf, box) in seed_boxes.items():
                sam2_id = reg.ensure_sam2_id(gid)
                c.sessions.sync_object_to_db(pid, reg.get(gid))
                res = c.models.sam2.add_points_or_box(pid, sf, sam2_id, box=box)
                c.sessions.persist_frame_segmentation(pid, res)

            min_sf = min(sf for sf, _ in seed_boxes.values())
            t_sam = time.perf_counter()
            for f_res in c.models.sam2.propagate(pid, start_frame_idx=min_sf, reverse=False):
                c.sessions.persist_frame_segmentation(pid, f_res)
            if min_sf > 0:
                for f_res in c.models.sam2.propagate(pid, start_frame_idx=min_sf, reverse=True):
                    c.sessions.persist_frame_segmentation(pid, f_res)
            sam2_prop_sec = c.device_manager.timed_sync(t_sam)
        stage2_diag = c.device_manager.diagnostics_dict()

        # 4. Depth Anything V2 Small (once per frame)
        c.models.unload_except(keep=set())
        c.models.depth.load()
        depth_load_sec = c.models.depth.load_time_sec
        t_dep = time.perf_counter()
        all_obs = c.repo.get_all_observations(pid)
        obs_by_f: dict[int, list[dict]] = {}
        for o in all_obs:
            obs_by_f.setdefault(int(o["frame_idx"]), []).append(o)
        for f_idx in sorted(obs_by_f):
            with Image.open(get_frame_path(dirs["frames"], f_idx)) as raw:
                img = raw.convert("RGB")
            dmap = c.models.depth.estimate_depth_map(img)
            for obs in obs_by_f[f_idx]:
                bbox = [obs["x1"], obs["y1"], obs["x2"], obs["y2"]] if obs.get("x1") is not None else None
                coords = c.models.depth.extract_object_3d(dmap, bbox=bbox)
                if coords:
                    c.repo.upsert_observation(
                        pid, f_idx, int(obs["global_id"]), bbox,
                        rel_x=coords[0], rel_y=coords[1], rel_z=coords[2],
                        state=str(obs["state"]),
                    )
        depth_total_sec = c.device_manager.timed_sync(t_dep)
        stage3_diag = c.device_manager.diagnostics_dict()

        # 5. Export benchmark
        t_exp = time.perf_counter()
        exp = c.exports.export_project(pid, ExportRequest())
        export_sec = round(time.perf_counter() - t_exp, 3)

        n_frames = meta.frame_count
        return {
            "video": str(video_path),
            "resolution": f"{meta.width}x{meta.height}",
            "frame_count": n_frames,
            "video_fps": meta.fps,
            "device": c.device_manager.device_str,
            "mps_verified": c.device_manager.mps_verified,
            "timings_sec": {
                "frame_extraction": extract_sec,
                "grounding_dino_load": gd_load_sec,
                "dinov2_load": dino_load_sec,
                "sam2_load": sam2_load_sec,
                "depth_load": depth_load_sec,
                "grounding_dino_inference": round(det_total_sec, 3),
                "bytetrack_dinov2_memory": round(track_total_sec, 3),
                "sam2_propagation": round(sam2_prop_sec, 3),
                "depth_inference": round(depth_total_sec, 3),
                "export_bundle": export_sec,
            },
            "throughput_fps": {
                "grounding_dino_fps": round(n_frames / max(1e-3, det_total_sec), 2),
                "tracking_assoc_fps": round(n_frames / max(1e-3, track_total_sec), 2),
                "sam2_propagation_fps": round(n_frames / max(1e-3, sam2_prop_sec), 2) if sam2_prop_sec > 0 else 0.0,
                "depth_fps": round(len(obs_by_f) / max(1e-3, depth_total_sec), 2) if obs_by_f else 0.0,
            },
            "memory_mb": {
                "stage1_peak_rss": stage1_diag["process_peak_rss_mb"],
                "stage1_mps_driver": stage1_diag["mps_driver_allocated_mb"],
                "stage2_peak_rss": stage2_diag["process_peak_rss_mb"],
                "stage2_mps_driver": stage2_diag["mps_driver_allocated_mb"],
                "stage3_peak_rss": stage3_diag["process_peak_rss_mb"],
                "stage3_mps_driver": stage3_diag["mps_driver_allocated_mb"],
            },
            "tracking_metrics": {
                "global_objects": len(reg.all_objects()),
                "total_observations": len(all_obs),
                "reid_recoveries": reid_recoveries,
                "export_artifacts": len(exp.artifacts),
            },
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--prompt", type=str, default="ball. box.")
    args = parser.parse_args()

    vid = args.video or generate_occlusion_test_clip(REPO_ROOT / "test_videos" / "occlusion_reid_clip.mp4")
    results = run_benchmark(vid, args.prompt)
    print(json.dumps(results, indent=2))
