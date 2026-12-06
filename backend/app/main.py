"""FastAPI entry point for VISTA backend."""

from __future__ import annotations

import logging
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/vista_mpl")

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes_detection import router as detection_router
from app.api.routes_export import router as export_router
from app.api.routes_projects import router as projects_router
from app.api.routes_segmentation import router as segmentation_router
from app.api.routes_tracking import router as tracking_router
from app.api.routes_video import router as video_router
from app.config import get_settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    settings = get_settings()
    app = FastAPI(
        title="VISTA API",
        description="Video Intelligence, Segmentation & Tracking Application (Local Apple Silicon)",
        version="0.1.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(projects_router)
    app.include_router(video_router)
    app.include_router(segmentation_router)
    app.include_router(detection_router)
    app.include_router(tracking_router)
    app.include_router(export_router)
    return app


app = create_app()
