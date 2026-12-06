"""Project export generation and artifact download routes."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from app.db.models import ExportRecordOut, ExportRequest
from app.dependencies import AppContainer, get_container

router = APIRouter(prefix="/api/projects/{project_id}", tags=["export"])


@router.post("/export", response_model=ExportRecordOut)
async def create_export(
    project_id: str,
    payload: ExportRequest = ExportRequest(),
    c: AppContainer = Depends(get_container),
) -> ExportRecordOut:
    try:
        return await asyncio.to_thread(c.exports.export_project, project_id, payload)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/exports", response_model=list[ExportRecordOut])
def list_exports(
    project_id: str,
    c: AppContainer = Depends(get_container),
) -> list[ExportRecordOut]:
    if c.repo.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    return c.exports.list_exports(project_id)


@router.get("/exports/{export_id}/{filename}")
def download_export_artifact(
    project_id: str,
    export_id: str,
    filename: str,
    c: AppContainer = Depends(get_container),
) -> FileResponse:
    if c.repo.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    path = c.exports.resolve_export_file(project_id, export_id, filename)
    if path is None:
        raise HTTPException(status_code=404, detail="Export artifact not found.")
    return FileResponse(path=path, filename=path.name)
