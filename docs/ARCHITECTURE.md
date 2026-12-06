# VISTA — System Architecture

**VISTA (Video Intelligence, Segmentation & Tracking Application)** is a local-first, Apple Silicon (MPS)-accelerated browser application combining **SAM 2** interactive video segmentation with **Grounding DINO**, **ByteTrack**, **DINOv2**, **TrackMemoryBank**, and **Depth Anything V2 Small**.

---

## 1. High-Level System Diagram

```text
+-----------------------------------------------------------------------+
|              Frontend: Next.js + React + TypeScript + Tailwind        |
|  Dashboard (/): Create, Upload, Resume, Delete Projects               |
|  Workspace (/projects/[id]):                                          |
|    [Left: Object List] [Center: Video + Mapped Canvas] [Right: Inspect]|
|    [Bottom: Timeline, Playback, Track Lanes, Progress]                |
+-----------------------------------+-----------------------------------+
                                    | REST API + Server-Sent Events (SSE)
+-----------------------------------v-----------------------------------+
|                   Backend: FastAPI + Uvicorn (Python 3.11)            |
|  Routers: projects | video | segmentation | detection | tracking | exp|
|  JobRunner: Serialized inference lock + cancel flags + SSE progress   |
+-----------------------------------+-----------------------------------+
                                    |
+-----------------------------------v-----------------------------------+
|                     Core Coordination Layer                           |
|  DeviceManager (MPS / CPU)  |  ModelManager (Lazy Load / Unload)      |
|  ObjectRegistry (global_id <-> sam2_obj_id <-> bytetrack_id)          |
+-------+-------------------+-------------------+-------------------+---+
        |                   |                   |                   |
+-------v-------+   +-------v-------+   +-------v-------+   +-------v-------+
| SAM 2 Engine  |   | GroundingDINO |   | Tracker + ReID|   | Depth Engine  |
| VideoPredict  |   | Text->Boxes   |   | ByteTrack +   |   | DepthAnything |
| Point/Box/Mask|   | Candidate UI  |   | DINOv2 + Bank |   | V2 Small (1/f)|
+---------------+   +---------------+   +---------------+   +---------------+
        |                   |                   |                   |
+-------v-------------------v-------------------v-------------------v---+
|                       Local Persistence Layer                         |
|  SQLite (data/vista.db): projects, objects, prompts, track_frames     |
|  Filesystem (data/projects/<id>/): video, frames/, masks/, exports/   |
+-----------------------------------------------------------------------+
```

---

## 2. Core Design Decisions

### 2.1 Centralized `DeviceManager` & `ModelManager` (Apple M1 8 GB Constraint)
* **Device Priority:** `mps` (`torch.backends.mps.is_available()` and `is_built()`) → `cpu` fallback.
* **Inference Only:** Strictly `model.eval()` and `torch.inference_mode()`. Zero training or CUDA `autocast`.
* **Memory Safety:**
  * Single-flight `asyncio.Lock` around heavy GPU/MPS inference so concurrent browser requests cannot trigger unified-memory OOM.
  * SAM 2 initializes video sessions with `offload_video_to_cpu=True` and `offload_state_to_cpu=True` to keep MPS memory flat across multi-hundred-frame videos.
  * `ModelManager` loads models lazily on first use and exposes `unload(model_name)` + `torch.mps.empty_cache()` when switching between heavy engines if memory pressure is high.

### 2.2 Explicit `ObjectRegistry` (No ID Assumptions)
SAM 2 object IDs, ByteTrack local track IDs, and `TrackMemoryBank` global IDs are **never** assumed equal:
* `global_id` (`int`): Persistent identity stored in SQLite & shown in UI.
* `sam2_obj_id` (`int | None`): ID within the active SAM 2 video inference state.
* `bytetrack_id` (`int | None`): Short-term local ID from `ByteTrackTracker`.
* `ObjectRegistry` maintains bidirectional maps and prevents one `global_id` from binding to two active detections in the same frame.

### 2.3 Storage Layout (Local-First)
* **SQLite (`data/vista.db`):**
  * `projects` (id, name, video_path, width, height, fps, frame_count, status, created_at, updated_at)
  * `objects` (project_id, global_id, label, color, sam2_obj_id, bytetrack_id, state, first_frame, last_frame)
  * `prompts` (id, project_id, global_id, frame_idx, prompt_type, payload_json, created_at)
  * `track_observations` (project_id, frame_idx, global_id, bbox_json, confidence, mask_area, mask_path, rel_x, rel_y, rel_z, state)
* **Filesystem (`data/projects/{project_id}/`):**
  * `source/<safe_filename>` (uploaded video)
  * `frames/%06d.jpg` (cached extracted JPEG frames for fast random seek & SAM 2 video directory loading)
  * `masks/{frame_idx}_{global_id}.png` (compressed binary PNG masks — never keeping all full-res masks in RAM)
  * `embeddings/{global_id}.npy` (bounded appearance embedding history on disk rather than bloating SQLite)
  * `exports/` (annotated MP4, masks archive, trajectory CSV, metadata JSON)

### 2.4 Coordinate Transformation Contract
Frontend mouse clicks/drags occur in CSS canvas pixels and must pass through a deterministic invertible transform (`canvasToFrame` / `frameToCanvas`) accounting for:
1. Container aspect ratio & letterboxing offsets (`offsetX`, `offsetY`, `drawWidth`, `drawHeight`).
2. User zoom scale & pan translation.
3. Original video frame dimensions (`frameWidth`, `frameHeight`).

The backend **only** accepts original video-frame pixel coordinates (`0 <= x < width`, `0 <= y < height`).

---

## 3. Repository Directory Structure

```text
/Users/vedantsagwal/Vista/
├── docs/
│   ├── PROJECT_AUDIT.md
│   ├── ARCHITECTURE.md
│   ├── IMPLEMENTATION_PLAN.md
│   └── BENCHMARKS.md
├── research_original/
│   └── 3D_Tracker_Advanced.py        # Untouched reference from original notebook
├── test_videos/                      # User test videos + synthetic fixtures
├── checkpoints/                      # Single local cache for SAM 2 & model weights
├── data/                             # SQLite DB + project artifacts
├── backend/
│   ├── pyproject.toml
│   ├── app/
│   │   ├── main.py
│   │   ├── config.py
│   │   ├── db/
│   │   ├── core/                     # device_manager, model_manager, object_registry
│   │   ├── engines/                  # sam2_engine, grounding_dino, tracker, depth_engine
│   │   ├── services/                 # video_service, propagation_service, export_service
│   │   └── api/                      # FastAPI route modules
│   └── tests/
└── frontend/                         # Next.js (App Router) + TypeScript + Tailwind + shadcn/ui
```
