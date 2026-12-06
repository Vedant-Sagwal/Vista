# VISTA — Video Intelligence, Segmentation & Tracking Application

VISTA is a local-first browser workspace for interactive video segmentation, text-prompted object discovery, memory-augmented multi-object tracking, and relative 3D trajectory estimation—designed specifically for **Apple Silicon (M1/M2/M3/M4) using PyTorch MPS** with automatic CPU fallback.

All models run strictly in **inference-only mode** (`model.eval()` and `torch.inference_mode()`). No training, fine-tuning, cloud APIs, Redis, or Docker are required.

---

## Core Capabilities

* **Interactive SAM 2 Video Segmentation:** Positive/negative point clicks, bounding-box prompts, mask refinement, multi-object tracking, forward/backward/bidirectional propagation, and mid-video frame corrections.
* **Text-Prompted Discovery (Grounding DINO):** Enter natural phrases (e.g., `"the sheep on the left. basketball."`), inspect ranked candidate boxes on the frame, select candidates, and segment them directly with SAM 2.
* **Memory-Augmented Tracking & Re-Identification:** Coordinates `Grounding DINO` + `ByteTrack` + `DINOv2` embeddings + a refactored `TrackMemoryBank` + explicit `ObjectRegistry` (`global_id ↔ sam2_obj_id ↔ bytetrack_id`), supporting multi-frame confirmation, spatial/motion gating, and non-destructive `LOST → DORMANT` occlusion recovery.
* **Once-Per-Frame Relative 3D Depth:** Runs `Depth Anything V2 Small` once per frame on raw `predicted_depth`, samples median depth inside each SAM 2 mask, and renders 2D/3D relative trajectories (explicitly labeled as uncalibrated/relative).
* **Local Persistence & Full Exports:** SQLite (WAL mode) + disk-backed JPEG frames, compressed PNG masks, and `.npy` embeddings. Export H.264 annotated MP4 video (with configurable overlays), masks ZIP, trajectory CSV, object metadata JSON, relative 3D trajectory JSON, and project metadata JSON.

---

## Architecture & Directory Layout

```text
Vista/
├── backend/
│   ├── pyproject.toml
│   ├── requirements.txt        # Pinned Apple Silicon Python 3.11 dependencies
│   ├── app/
│   │   ├── main.py             # FastAPI app & CORS
│   │   ├── config.py           # Settings, local paths, model IDs
│   │   ├── dependencies.py     # Shared AppContainer
│   │   ├── core/
│   │   │   ├── device_manager.py   # MPS verification, sync, cleanup, CPU fallback
│   │   │   ├── model_manager.py    # Lazy loading, unloading, async inference lock
│   │   │   └── object_registry.py  # global_id <-> sam2_obj_id <-> bytetrack_id
│   │   ├── db/                 # SQLite WAL schema & repository
│   │   ├── engines/            # sam2_engine, grounding_dino, tracker, depth_engine
│   │   ├── services/           # video, mask, session, job_manager, tracking, export
│   │   └── api/                # projects, video, segmentation, detection, tracking, export
│   ├── scripts/                # MPS verification & benchmark scripts
│   └── tests/                  # Pytest unit & integration suite
├── frontend/                   # Next.js 15 + TypeScript + Tailwind + Lucide
├── checkpoints/                # Local SAM 2 checkpoint cache
├── data/                       # SQLite DB (vista.db) & per-project files
├── docs/                       # PROJECT_AUDIT.md, ARCHITECTURE.md, IMPLEMENTATION_PLAN.md, BENCHMARKS.md
├── research_original/          # Untouched reference script from original notebook
└── test_videos/                # Sample / evaluation videos
```

---

## Prerequisites & Setup

### System Requirements
* macOS on Apple Silicon (`arm64`), or Linux/macOS CPU fallback
* Python `3.11` (recommended via Homebrew or Miniforge) and `uv` (or `pip`)
* Node.js `>= 20` and `npm`
* `ffmpeg` (optional, used to transcode exported MP4s to browser-native H.264)

### 1. Backend Environment Setup

```bash
cd /Users/vedantsagwal/Vista

# Create isolated Python 3.11 environment
uv venv backend/.venv --python 3.11

# Install pinned dependencies
uv pip install --python backend/.venv/bin/python -r backend/requirements.txt
uv pip install --python backend/.venv/bin/python -e backend --no-deps
```

### 2. Model Checkpoint Setup

**SAM 2.1 Tiny** (recommended for 8 GB unified memory):
```bash
mkdir -p checkpoints
curl -fL -o checkpoints/sam2.1_hiera_tiny.pt \
  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
```

HuggingFace models are downloaded once automatically into your local HuggingFace cache (`~/.cache/huggingface`) on first use:
* `IDEA-Research/grounding-dino-base`
* `facebook/dinov2-small`
* `depth-anything/Depth-Anything-V2-Small-hf`

---

## Running VISTA Locally

Open two terminals from `/Users/vedantsagwal/Vista`:

### Terminal 1 — FastAPI Backend (port 8000)
```bash
cd /Users/vedantsagwal/Vista
PYTHONPATH=backend backend/.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Terminal 2 — Next.js Frontend (port 3000)
```bash
cd /Users/vedantsagwal/Vista/frontend
npm install
npm run dev
```

Open **http://localhost:3000** in your browser.

---

## Testing & Benchmarking

```bash
# Backend unit & integration tests (runs on Apple Silicon MPS when available)
cd /Users/vedantsagwal/Vista
backend/.venv/bin/pytest backend/tests -v

# Frontend coordinate transform unit tests & production build check
cd /Users/vedantsagwal/Vista/frontend
npm run test:coords
npm run build

# Benchmark on default occlusion clip (or pass your own video & prompt)
cd /Users/vedantsagwal/Vista
PYTHONPATH=backend backend/.venv/bin/python backend/scripts/benchmark_vista.py
PYTHONPATH=backend backend/.venv/bin/python backend/scripts/benchmark_vista.py \
  --video test_videos/basketball.mp4 --prompt "person. basketball."
```

---

## Known Apple Silicon / MPS Limitations & Troubleshooting

1. **8 GB Unified Memory Budget:** Running all 4 vision models simultaneously on an 8 GB M1 exceeds `mps_recommended_max_mb` (~5.3 GB). VISTA mitigates this by:
   * Loading models lazily and running multi-stage tracking (`Grounding DINO + DINOv2` → unload → `SAM 2` → unload → `Depth Anything V2 Small`).
   * Serializing heavy inference requests via `ModelManager.inference_guard()`.
   * Providing a **Free RAM** button (`POST /api/system/unload`) in the workspace header.
2. **SAM 2 PyTorch MPS Patches (Handled Automatically):**
   * `sam2.modeling.backbones.hieradet.do_pool` receives non-contiguous `torch.unbind` views that corrupt `MaxPool2d` strides on PyTorch 2.7.1 MPS; `SAM2Engine` patches `.contiguous()` at load time.
   * `RoPEAttention` / `Attention` receive mixed `float32`/`bfloat16` tensors from `sam2`'s `maskmem_features`; `SAM2Engine` aligns dtypes and chunks large memory-attention queries (`1024` tokens/chunk) to cut MPS attention memory by ~4×.
   * `offload_state_to_cpu=True` triggers an MPS `to("cpu", non_blocking=True)` read-before-write race in `sam2`; VISTA keeps `offload_video_to_cpu=True` and `offload_state_to_cpu=False`.
3. **SAM 2 Optional CUDA Post-Processing (`_C`):** On macOS without CUDA, `sam2`'s C++ `fill_holes_in_mask_scores` extension is unavailable; `SAM2Engine` sets `apply_postprocessing=False` cleanly.
4. **Monocular 3D Coordinates Are Relative:** `Depth Anything V2 Small` outputs relative inverse depth without camera calibration. All 3D `(X, Y, Z)` coordinates are approximate relative camera-space values (`is_calibrated_metric: false`).
5. **CPU Fallback:** To force CPU execution for debugging, launch the backend with `VISTA_DEVICE=cpu`.
