"""Centralized configuration for the VISTA backend."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings loaded from environment or sensible local defaults."""

    model_config = SettingsConfigDict(env_prefix="VISTA_", extra="ignore")

    repo_root: Path = REPO_ROOT
    data_dir: Path = REPO_ROOT / "data"
    projects_dir: Path = REPO_ROOT / "data" / "projects"
    db_path: Path = REPO_ROOT / "data" / "vista.db"
    checkpoints_dir: Path = REPO_ROOT / "checkpoints"
    sam2_checkpoint: Path = REPO_ROOT / "checkpoints" / "sam2.1_hiera_tiny.pt"
    sam2_config: str = "configs/sam2.1/sam2.1_hiera_t.yaml"

    grounding_dino_model_id: str = "IDEA-Research/grounding-dino-base"
    dinov2_model_id: str = "facebook/dinov2-small"
    depth_model_id: str = "depth-anything/Depth-Anything-V2-Small-hf"

    allowed_video_extensions: tuple[str, ...] = (".mp4", ".mov", ".avi", ".mkv", ".webm")
    max_upload_mb: int = 2048
    min_free_disk_mb: int = 512
    frame_jpeg_quality: int = 90
    cors_origins: list[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]

    def ensure_directories(self) -> None:
        """Create required local storage directories if they do not exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance with initialized local directories."""
    settings = Settings()
    settings.ensure_directories()
    return settings
