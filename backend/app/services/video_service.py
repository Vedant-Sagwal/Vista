"""Video validation, metadata extraction, thumbnailing, and frame caching."""

from __future__ import annotations

import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
from fastapi import UploadFile

from app.config import Settings

logger = logging.getLogger(__name__)

SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True)
class VideoMetadata:
    """Extracted metadata and frame cache paths for an uploaded video."""

    video_path: Path
    frames_dir: Path
    thumbnail_path: Path
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float


def sanitize_filename(filename: str) -> str:
    """Sanitize a user-supplied filename to prevent path traversal or unsafe characters."""
    base = Path(filename or "video.mp4").name
    cleaned = SAFE_FILENAME_RE.sub("_", base).strip("._")
    if not cleaned:
        cleaned = "video.mp4"
    return cleaned[:120]


def check_disk_space(target_dir: Path, min_free_mb: int) -> None:
    """Raise RuntimeError if available disk space is below `min_free_mb`."""
    target_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(target_dir)
    free_mb = usage.free / (1024 * 1024)
    if free_mb < min_free_mb:
        raise RuntimeError(
            f"Insufficient disk space ({free_mb:.1f} MB free, need at least {min_free_mb} MB)."
        )


def project_dirs(settings: Settings, project_id: str) -> dict[str, Path]:
    """Return canonical directory paths for a project."""
    root = settings.projects_dir / project_id
    return {
        "root": root,
        "source": root / "source",
        "frames": root / "frames",
        "masks": root / "masks",
        "embeddings": root / "embeddings",
        "exports": root / "exports",
    }


def ensure_project_dirs(settings: Settings, project_id: str) -> dict[str, Path]:
    """Create and return project directories."""
    dirs = project_dirs(settings, project_id)
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def delete_project_files(settings: Settings, project_id: str) -> None:
    """Delete all stored files for `project_id`."""
    root = settings.projects_dir / project_id
    if root.exists():
        shutil.rmtree(root, ignore_errors=True)


async def save_upload_to_disk(
    upload: UploadFile,
    dest_path: Path,
    max_mb: int,
) -> int:
    """Stream an uploaded video file to disk without loading it entirely into RAM."""
    max_bytes = max_mb * 1024 * 1024
    total_written = 0
    chunk_size = 1024 * 1024  # 1 MB chunks
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    with dest_path.open("wb") as f:
        while True:
            chunk = await upload.read(chunk_size)
            if not chunk:
                break
            total_written += len(chunk)
            if total_written > max_bytes:
                f.close()
                dest_path.unlink(missing_ok=True)
                raise ValueError(f"Uploaded video exceeds max limit of {max_mb} MB.")
            f.write(chunk)

    if total_written == 0:
        dest_path.unlink(missing_ok=True)
        raise ValueError("Uploaded file is empty.")

    return total_written


def extract_frames_and_metadata(
    video_path: Path,
    frames_dir: Path,
    thumbnail_path: Path,
    jpeg_quality: int = 90,
) -> VideoMetadata:
    """Extract video metadata, thumbnail, and `%06d.jpg` cached frames cleanly."""
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video file: {video_path.name}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not (fps > 0 and fps < 240.0):
            fps = 25.0

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
        frame_idx = 0
        thumbnail_saved = False

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if width == 0 or height == 0:
                height, width = frame.shape[:2]

            frame_file = frames_dir / f"{frame_idx:06d}.jpg"
            cv2.imwrite(str(frame_file), frame, encode_params)

            if not thumbnail_saved:
                # Save thumbnail at frame 0 (max width 480px)
                thumb_w = min(480, width)
                thumb_h = max(1, int(round(height * (thumb_w / max(1, width)))))
                thumb = cv2.resize(frame, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(thumbnail_path), thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                thumbnail_saved = True

            frame_idx += 1

        if frame_idx == 0:
            raise RuntimeError("Uploaded video contains 0 readable frames.")

        duration_sec = round(frame_idx / fps, 3) if fps > 0 else 0.0
        logger.info(
            "Extracted %d frames (%dx%d @ %.2f FPS) from %s",
            frame_idx,
            width,
            height,
            fps,
            video_path.name,
        )
        return VideoMetadata(
            video_path=video_path,
            frames_dir=frames_dir,
            thumbnail_path=thumbnail_path,
            width=width,
            height=height,
            fps=round(fps, 3),
            frame_count=frame_idx,
            duration_sec=duration_sec,
        )
    finally:
        cap.release()


def get_frame_path(frames_dir: Path, frame_idx: int) -> Path:
    """Return path to cached JPEG frame."""
    return frames_dir / f"{frame_idx:06d}.jpg"
