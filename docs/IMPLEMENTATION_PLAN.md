# VISTA — Implementation Plan (5 Collaborative Steps / 9 Milestones)

Each step produces a working, tested slice of VISTA and ends with a thorough walkthrough and technical slide-style summary before moving to the next step.

---

## Step 1: Audit, Local Environment, MPS & Standalone SAM 2 (Milestones 0 & 1)
* **Milestone 0:** Preserve `research_original/3D_Tracker_Advanced.py`; author `PROJECT_AUDIT.md`, `ARCHITECTURE.md`, and `IMPLEMENTATION_PLAN.md`.
* **Milestone 1:**
  * Create isolated Python 3.11 environment (`backend/.venv`) with `uv`.
  * Install PyTorch (Apple Silicon MPS), OpenCV, NumPy, FastAPI, Pydantic, and official `sam2`.
  * Download `sam2.1_hiera_tiny.pt` (and verify config) into `checkpoints/`.
  * Implement `backend/app/core/device_manager.py` (MPS verification, synchronization, CPU fallback, memory reporting).
  * Implement `backend/app/engines/sam2_engine.py` (video session init with CPU frame offloading, point/box prompts, multi-object forward/backward propagation, mask/bbox/area extraction).
  * Create and run `backend/tests/test_sam2_standalone.py` on MPS (using a synthetic multi-object test video + any clip in `test_videos/`) verifying point prompts, negative refinements, multi-object IDs, and propagation.

## Step 2: FastAPI Backend Core & Next.js Workspace Shell (Milestones 2 & 3)
* **Milestone 2:**
  * Implement `backend/app/config.py`, SQLite database schema (`backend/app/db/`), and `ModelManager`.
  * Build video upload, validation, safe filenames, metadata extraction, and JPEG frame caching (`video_service.py`).
  * Expose FastAPI REST endpoints for projects (`/api/projects*`) and video/frames (`/api/projects/{id}/video`, `/frames/{idx}`).
  * Add pytest coverage for project CRUD, upload validation, and frame extraction.
* **Milestone 3:**
  * Initialize Next.js + TypeScript + Tailwind CSS + shadcn/ui + Lucide icons in `frontend/`.
  * Build dark-mode **Dashboard** (project list, create/upload, thumbnails, delete) and **Workspace** layout (Left Object Sidebar, Center Video/Canvas, Right Inspector, Bottom Timeline).
  * Implement pure, unit-tested coordinate transform utilities (`canvasToFrame` / `frameToCanvas`) with zoom, pan, and letterboxing support.

## Step 3: Interactive SAM 2 in Browser & Text-Based Detection (Milestones 4 & 5)
* **Milestone 4:**
  * Expose SAM 2 session/point/box/propagate/remove endpoints + SSE progress streaming.
  * Wire interactive canvas: click-to-segment (pos/neg points), bounding-box drag, multi-object mask overlays with consistent colors, forward/backward/bidirectional propagation, and mid-video frame corrections.
* **Milestone 5:**
  * Refactor Grounding DINO (`IDEA-Research/grounding-dino-base`) into `backend/app/engines/grounding_dino.py` with MPS verification/CPU fallback and dynamic label handling.
  * Expose `POST /api/projects/{id}/detection/text-prompt`.
  * Build candidate bounding-box overlay & selection UI in the frontend so selected boxes feed directly into SAM 2 segmentation.

## Step 4: Memory-Augmented Tracking & Relative 3D Depth (Milestones 6 & 7)
* **Milestone 6:**
  * Implement `ObjectRegistry` (`global_id <-> sam2_obj_id <-> bytetrack_id`).
  * Refactor `ByteTrackTracker`, `DINOv2Embedder` (`facebook/dinov2-small`), and `TrackMemoryBank` into `backend/app/engines/tracker.py` fixing all audit bugs (stale `local_to_global`, active-ID collision, multi-frame re-ID confirmation, spatial/motion gating, dormant memory).
  * Expose tracking endpoints + SSE progress and display tracking state/re-ID history in the Inspector.
* **Milestone 7:**
  * Refactor Depth Anything V2 Small into `backend/app/engines/depth_engine.py`: **one depth map per frame**, mask-interior median sampling, consistent relative depth handling, clearly labeled uncalibrated 3D coordinates.
  * Visualize per-object 2D/3D trajectories in the Right Inspector / Trajectory panel.

## Step 5: Persistence, Exports, Optimization & Final Validation (Milestones 8 & 9)
* **Milestone 8:**
  * Full project save/resume (restoring objects, prompts, masks, and tracking metadata from SQLite + disk).
  * Export pipeline (`export_service.py`): annotated MP4 video (masks + boxes + global IDs + labels + optional trajectories/depth), mask archive, trajectory CSV, object metadata JSON, and relative 3D data.
  * Chunked frame processing, mask compression, cancellation support, and MPS memory profiling.
* **Milestone 9:**
  * End-to-end test suite across backend & frontend coordinate math; benchmark runs on basketball/sheep/test videos.
  * Author `docs/BENCHMARKS.md` and `README.md` (setup, checkpoints, running backend/frontend, testing, MPS limitations & troubleshooting).
