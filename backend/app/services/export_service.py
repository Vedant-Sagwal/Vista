"""Export service generating annotated MP4, mask ZIP, CSV, and JSON reports.

Processes frames sequentially to maintain O(1) RAM usage even on long videos.
"""

from __future__ import annotations

import csv
import json
import logging
import shutil
import subprocess
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.config import Settings
from app.db.models import ExportArtifactOut, ExportRecordOut, ExportRequest
from app.db.repository import VistaRepository
from app.services.mask_service import hex_to_rgb, load_binary_mask
from app.services.video_service import get_frame_path, project_dirs

logger = logging.getLogger(__name__)


def _hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    r, g, b = hex_to_rgb(hex_color)
    return (b, g, r)


def _transcode_h264_if_available(raw_mp4: Path, final_mp4: Path) -> Path:
    """Transcode OpenCV `mp4v` video to browser-compatible H.264 if `ffmpeg` exists."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raw_mp4.replace(final_mp4)
        return final_mp4

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(raw_mp4),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-loglevel",
        "error",
        str(final_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode == 0 and final_mp4.exists() and final_mp4.stat().st_size > 0:
        raw_mp4.unlink(missing_ok=True)
        return final_mp4

    logger.warning("ffmpeg H.264 transcode failed (%s); keeping mp4v output.", proc.stderr)
    raw_mp4.replace(final_mp4)
    return final_mp4


class ExportService:
    """Builds and lists downloadable project export bundles."""

    def __init__(self, settings: Settings, repo: VistaRepository) -> None:
        self.settings = settings
        self.repo = repo

    def export_project(
        self,
        project_id: str,
        options: ExportRequest,
    ) -> ExportRecordOut:
        project = self.repo.get_project(project_id)
        if project is None:
            raise KeyError("Project not found.")
        frame_count = int(project.get("frame_count") or 0)
        if frame_count <= 0:
            raise ValueError("Cannot export a project with 0 video frames.")

        dirs = project_dirs(self.settings, project_id)
        export_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        export_dir = dirs["exports"] / export_id
        export_dir.mkdir(parents=True, exist_ok=True)

        objects = self.repo.list_objects(project_id)
        obj_map = {int(o["global_id"]): o for o in objects}
        all_obs = self.repo.get_all_observations(project_id)
        prompts = self.repo.list_prompts(project_id)

        obs_by_frame: dict[int, list[dict[str, Any]]] = {}
        obs_by_gid: dict[int, list[dict[str, Any]]] = {}
        for row in all_obs:
            obs_by_frame.setdefault(int(row["frame_idx"]), []).append(row)
            obs_by_gid.setdefault(int(row["global_id"]), []).append(row)

        # 1. Render annotated MP4 frame-by-frame (O(1) RAM)
        mp4_path = self._render_annotated_video(
            frames_dir=dirs["frames"],
            export_dir=export_dir,
            frame_count=frame_count,
            width=int(project["width"]),
            height=int(project["height"]),
            fps=float(project.get("fps") or 25.0),
            obs_by_frame=obs_by_frame,
            obj_map=obj_map,
            options=options,
        )

        # 2. Export segmentation masks ZIP archive
        masks_zip_path = self._export_masks_zip(
            export_dir=export_dir,
            all_obs=all_obs,
        )

        # 3. Export object-wise trajectory CSV
        csv_path = self._export_trajectories_csv(
            export_dir=export_dir,
            all_obs=all_obs,
        )

        # 4. Export object metadata & gap summary JSON
        obj_meta_path = self._export_objects_metadata_json(
            export_dir=export_dir,
            objects=objects,
            obs_by_gid=obs_by_gid,
            frame_count=frame_count,
        )

        # 5. Export approximate relative 3D trajectories JSON
        traj_3d_path = self._export_3d_trajectories_json(
            export_dir=export_dir,
            objects=objects,
            obs_by_gid=obs_by_gid,
        )

        # 6. Export full project metadata JSON
        proj_meta_path = export_dir / "project_metadata.json"
        proj_meta_path.write_text(
            json.dumps(
                {
                    "project": project,
                    "export_id": export_id,
                    "options": options.model_dump(),
                    "prompt_count": len(prompts),
                    "prompts": prompts,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        artifact_specs = [
            ("Annotated MP4 Video", mp4_path, "video/mp4"),
            ("Segmentation Masks Archive", masks_zip_path, "application/zip"),
            ("Object Trajectories CSV", csv_path, "text/csv"),
            ("Object Metadata JSON", obj_meta_path, "application/json"),
            ("Approximate 3D Trajectories JSON", traj_3d_path, "application/json"),
            ("Project Metadata JSON", proj_meta_path, "application/json"),
        ]

        artifacts = [
            ExportArtifactOut(
                name=label,
                filename=path.name,
                content_type=ctype,
                size_bytes=path.stat().st_size,
                download_url=f"/api/projects/{project_id}/exports/{export_id}/{path.name}",
            )
            for label, path, ctype in artifact_specs
        ]

        record = ExportRecordOut(
            export_id=export_id,
            project_id=project_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            options=options,
            artifacts=artifacts,
        )
        (export_dir / "manifest.json").write_text(
            record.model_dump_json(indent=2),
            encoding="utf-8",
        )
        return record

    def list_exports(self, project_id: str) -> list[ExportRecordOut]:
        exports_root = project_dirs(self.settings, project_id)["exports"]
        if not exports_root.exists():
            return []
        records: list[ExportRecordOut] = []
        for manifest in sorted(exports_root.glob("*/manifest.json"), reverse=True):
            try:
                records.append(ExportRecordOut.model_validate_json(manifest.read_text(encoding="utf-8")))
            except Exception as exc:
                logger.warning("Skipping corrupt export manifest %s: %s", manifest, exc)
        return records

    def resolve_export_file(
        self,
        project_id: str,
        export_id: str,
        filename: str,
    ) -> Path | None:
        safe_export = Path(export_id).name
        safe_file = Path(filename).name
        if safe_export != export_id or safe_file != filename:
            return None
        path = project_dirs(self.settings, project_id)["exports"] / safe_export / safe_file
        return path if path.exists() and path.is_file() else None

    def _render_annotated_video(
        self,
        frames_dir: Path,
        export_dir: Path,
        frame_count: int,
        width: int,
        height: int,
        fps: float,
        obs_by_frame: dict[int, list[dict[str, Any]]],
        obj_map: dict[int, dict[str, Any]],
        options: ExportRequest,
    ) -> Path:
        raw_mp4 = export_dir / "annotated_raw.mp4"
        final_mp4 = export_dir / "annotated.mp4"
        safe_fps = fps if (np.isfinite(fps) and fps > 0) else 25.0
        writer = cv2.VideoWriter(
            str(raw_mp4),
            cv2.VideoWriter_fourcc(*"mp4v"),
            safe_fps,
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError("Could not initialize OpenCV VideoWriter for export.")

        trail_history: dict[int, list[tuple[int, int]]] = {}

        try:
            for frame_idx in range(frame_count):
                frame_path = get_frame_path(frames_dir, frame_idx)
                frame = cv2.imread(str(frame_path))
                if frame is None:
                    continue

                frame_obs = obs_by_frame.get(frame_idx, [])
                for obs in frame_obs:
                    gid = int(obs["global_id"])
                    obj = obj_map.get(gid, {})
                    color_hex = str(obs.get("color") or obj.get("color") or "#22C55E")
                    bgr = _hex_to_bgr(color_hex)

                    # Optional binary mask overlay
                    if options.include_masks and obs.get("mask_path"):
                        mask_bool = load_binary_mask(Path(obs["mask_path"]))
                        if mask_bool is not None and mask_bool.shape == frame.shape[:2]:
                            overlay = frame.copy()
                            overlay[mask_bool] = bgr
                            frame = cv2.addWeighted(overlay, 0.42, frame, 0.58, 0.0)
                            contours, _ = cv2.findContours(
                                mask_bool.astype(np.uint8) * 255,
                                cv2.RETR_EXTERNAL,
                                cv2.CHAIN_APPROX_SIMPLE,
                            )
                            cv2.drawContours(frame, contours, -1, bgr, 2)

                    # Bounding box + center trail update
                    if obs.get("x1") is not None:
                        x1, y1, x2, y2 = (
                            int(round(obs["x1"])),
                            int(round(obs["y1"])),
                            int(round(obs["x2"])),
                            int(round(obs["y2"])),
                        )
                        cx = int(round((x1 + x2) / 2.0))
                        cy = int(round((y1 + y2) / 2.0))
                        trail_history.setdefault(gid, []).append((cx, cy))
                        if len(trail_history[gid]) > 45:
                            trail_history[gid] = trail_history[gid][-45:]

                        if options.include_boxes:
                            cv2.rectangle(frame, (x1, y1), (x2, y2), bgr, 2)

                        parts: list[str] = []
                        if options.include_ids:
                            parts.append(f"#{gid}")
                        if options.include_labels:
                            parts.append(str(obs.get("label") or obj.get("label") or "object"))
                        if options.include_depth and obs.get("rel_z") is not None:
                            parts.append(f"Z~{float(obs['rel_z']):.2f}")

                        if parts:
                            text = " ".join(parts)
                            cv2.putText(
                                frame,
                                text,
                                (max(4, x1), max(20, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.55,
                                (0, 0, 0),
                                3,
                                cv2.LINE_AA,
                            )
                            cv2.putText(
                                frame,
                                text,
                                (max(4, x1), max(20, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.55,
                                bgr,
                                1,
                                cv2.LINE_AA,
                            )

                if options.include_trajectories:
                    for gid, pts in trail_history.items():
                        if len(pts) < 2:
                            continue
                        color_hex = str(obj_map.get(gid, {}).get("color") or "#22C55E")
                        bgr = _hex_to_bgr(color_hex)
                        arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
                        cv2.polylines(frame, [arr], isClosed=False, color=bgr, thickness=2)

                writer.write(frame)
        finally:
            writer.release()

        return _transcode_h264_if_available(raw_mp4, final_mp4)

    @staticmethod
    def _export_masks_zip(export_dir: Path, all_obs: list[dict[str, Any]]) -> Path:
        zip_path = export_dir / "masks.zip"
        index_rows: list[dict[str, Any]] = []
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for obs in all_obs:
                mpath = obs.get("mask_path")
                if not mpath:
                    continue
                p = Path(mpath)
                if not p.exists():
                    continue
                arcname = f"masks/{p.name}"
                zf.write(p, arcname=arcname)
                index_rows.append(
                    {
                        "frame_idx": int(obs["frame_idx"]),
                        "global_id": int(obs["global_id"]),
                        "label": obs.get("label"),
                        "mask_area": int(obs.get("mask_area") or 0),
                        "file": arcname,
                    }
                )
            zf.writestr("masks_index.json", json.dumps(index_rows, indent=2))
        return zip_path

    @staticmethod
    def _export_trajectories_csv(export_dir: Path, all_obs: list[dict[str, Any]]) -> Path:
        csv_path = export_dir / "trajectories.csv"
        fieldnames = [
            "frame_idx",
            "global_id",
            "label",
            "state",
            "confidence",
            "x1",
            "y1",
            "x2",
            "y2",
            "center_x",
            "center_y",
            "mask_area",
            "relative_x",
            "relative_y",
            "relative_z",
            "is_calibrated_metric",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for obs in all_obs:
                x1, y1, x2, y2 = obs.get("x1"), obs.get("y1"), obs.get("x2"), obs.get("y2")
                cx = round((x1 + x2) / 2.0, 2) if x1 is not None and x2 is not None else None
                cy = round((y1 + y2) / 2.0, 2) if y1 is not None and y2 is not None else None
                writer.writerow(
                    {
                        "frame_idx": int(obs["frame_idx"]),
                        "global_id": int(obs["global_id"]),
                        "label": obs.get("label"),
                        "state": obs.get("state"),
                        "confidence": obs.get("confidence"),
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "center_x": cx,
                        "center_y": cy,
                        "mask_area": obs.get("mask_area"),
                        "relative_x": obs.get("rel_x"),
                        "relative_y": obs.get("rel_y"),
                        "relative_z": obs.get("rel_z"),
                        "is_calibrated_metric": False,
                    }
                )
        return csv_path

    @staticmethod
    def _export_objects_metadata_json(
        export_dir: Path,
        objects: list[dict[str, Any]],
        obs_by_gid: dict[int, list[dict[str, Any]]],
        frame_count: int,
    ) -> Path:
        out_path = export_dir / "objects_metadata.json"
        summaries: list[dict[str, Any]] = []
        for obj in objects:
            gid = int(obj["global_id"])
            rows = sorted(obs_by_gid.get(gid, []), key=lambda r: int(r["frame_idx"]))
            frames = [int(r["frame_idx"]) for r in rows]
            gaps = []
            for prev_f, next_f in zip(frames[:-1], frames[1:]):
                missing = next_f - prev_f - 1
                if missing > 0:
                    gaps.append(
                        {
                            "previous_frame": prev_f,
                            "next_frame": next_f,
                            "missing_frames": missing,
                        }
                    )
            span = (frames[-1] - frames[0] + 1) if frames else 0
            coverage = round(len(frames) / max(1, span), 4) if span > 0 else 0.0
            summaries.append(
                {
                    **obj,
                    "observed_frames": len(frames),
                    "span_frames": span,
                    "observation_coverage": coverage,
                    "track_gaps": gaps,
                }
            )
        out_path.write_text(
            json.dumps(
                {
                    "total_video_frames": frame_count,
                    "num_objects": len(summaries),
                    "objects": summaries,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return out_path

    @staticmethod
    def _export_3d_trajectories_json(
        export_dir: Path,
        objects: list[dict[str, Any]],
        obs_by_gid: dict[int, list[dict[str, Any]]],
    ) -> Path:
        out_path = export_dir / "trajectories_3d.json"
        payload = {
            "is_calibrated_metric": False,
            "coordinate_note": (
                "Approximate relative camera-space coordinates derived from monocular "
                "Depth Anything V2 Small with placeholder intrinsics (fx=fy=width). "
                "Not metric distances."
            ),
            "objects": [],
        }
        for obj in objects:
            gid = int(obj["global_id"])
            rows = sorted(obs_by_gid.get(gid, []), key=lambda r: int(r["frame_idx"]))
            payload["objects"].append(
                {
                    "global_id": gid,
                    "label": obj["label"],
                    "color": obj["color"],
                    "points": [
                        {
                            "frame_idx": int(r["frame_idx"]),
                            "rel_x": r.get("rel_x"),
                            "rel_y": r.get("rel_y"),
                            "rel_z": r.get("rel_z"),
                        }
                        for r in rows
                    ],
                }
            )
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path
