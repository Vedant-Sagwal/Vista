"""Application container wiring shared VISTA services, DB, and models."""

from __future__ import annotations

from functools import lru_cache

from app.config import Settings, get_settings
from app.core.device_manager import DeviceManager
from app.core.model_manager import ModelManager
from app.db.database import Database
from app.db.repository import VistaRepository
from app.services.export_service import ExportService
from app.services.job_manager import JobManager
from app.services.session_service import ProjectSessionService
from app.services.tracking_service import TrackingPipelineService


class AppContainer:
    """Singleton dependency container for FastAPI routes and tests."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_directories()
        self.device_manager = DeviceManager()
        self.db = Database(self.settings.db_path)
        self.repo = VistaRepository(self.db)
        self.models = ModelManager(self.settings, self.device_manager)
        self.jobs = JobManager(self.repo)
        self.sessions = ProjectSessionService(self.settings, self.repo, self.models)
        self.tracking = TrackingPipelineService(
            settings=self.settings,
            repo=self.repo,
            models=self.models,
            sessions=self.sessions,
            jobs=self.jobs,
        )
        self.exports = ExportService(settings=self.settings, repo=self.repo)


@lru_cache(maxsize=1)
def get_container() -> AppContainer:
    """Return cached singleton AppContainer."""
    return AppContainer()
