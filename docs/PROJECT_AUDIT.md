# VISTA — Project Audit (`3D_Tracker_Advanced.py`)

**Audited Source:** [3D_Tracker_Advanced.py](file:///Users/vedantsagwal/Vista/research_original/3D_Tracker_Advanced.py) (preserved verbatim from Google Colab export of `3D_Tracker_Advanced.ipynb`).
**Target Machine Observed:** Apple M1 (`arm64`), macOS `26.6.2`, `8 GB` Unified Memory (`8,589,934,592` bytes), `46 GiB` free disk space, Miniforge `Python 3.13.12`, `uv`, `Node v23.11.0`, `npm 10.9.2`.

---

## 1. Existing Pipeline Inventory & Reusable Components

| Component | Current Implementation in `3D_Tracker_Advanced.py` | Reusable? | Notes for VISTA Integration |
| :--- | :--- | :--- | :--- |
| **Grounding DINO** | HuggingFace `transformers` (`IDEA-Research/grounding-dino-base`) via `AutoProcessor` + `AutoModelForZeroShotObjectDetection` | **Yes (Refactor)** | Using HF `transformers` avoids CUDA-only C++ `ms_deform_attn` compilation! Needs MPS verification + CPU fallback and dynamic class mapping. |
| **ByteTrack** | `trackers.ByteTrackTracker` + `supervision.Detections` (`sv.Detections`) | **Yes (Refactor)** | Must pass actual video FPS (currently hardcoded to `25.0` in cell 1 and fixed in `run_memory_tracking`) and isolate tracker instances per session. |
| **DINOv2 Embeddings** | `facebook/dinov2-small` (`AutoImageProcessor`, `AutoModel`, CLS token `outputs.last_hidden_state[:, 0, :]`, L2-normalized `384`-d vector) | **Yes (Refactor)** | Compact 384-d embeddings are fast and light. Must keep crop-size validation and batch/MPS handling. |
| **Memory Bank** | `TrackMemory` dataclass + `TrackMemoryBank` (`create`, `update`, `mark_unseen`, `summary`) + `average_embedding` + `cosine_similarity` | **Partial (Heavy Refactor)** | Core data model is sound, but re-ID, expiration, confirmation, and `local_to_global` mapping have critical bugs detailed below. |
| **Depth Anything V2** | `transformers.pipeline(task="depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf")` + `pixel_to_3d` | **Partial (Refactor)** | Currently runs per-object instead of per-frame and reads normalized `uint8` PIL `depth` rather than raw tensor `predicted_depth`. |
| **SAM 2** | *Not present in original notebook* | **New Module** | Must be built from official `sam2` video predictor APIs with `offload_video_to_cpu=True` for Apple M1 8 GB. |
| **Evaluation & Metrics** | Pandas track summary, gap detection (`gap_df`), 2D/3D plots, `evaluation_summary.json` | **Yes (Refactor)** | Reusable analytics logic for backend reporting and export/validation tests. |

---

## 2. Specific Bugs, Gaps & Bottlenecks Found

### Bug 1 — Depth Model Called Per Object Instead of Once Per Frame
* **Where:** `run_memory_tracking` calls `estimate_relative_3d(image, box)` inside the `for i, box in enumerate(tracked.xyxy):` loop.
* **Impact:** Every frame runs `depth_estimator(image)` $N$ times for $N$ objects on the exact same image, multiplying depth inference latency by $N$.
* **Fix in VISTA:** Compute the depth map **at most once per frame** and pass the shared depth array to all objects in that frame (sampling median depth inside the SAM 2 segmentation mask when available, falling back to bbox).

### Bug 2 — Hardcoded `class_map` Silently Drops Prompted Classes
* **Where:** `run_memory_tracking` sets `TEXT_PROMPT = "sheep."`, then maps labels with `class_map = {"person": 0, "ball": 1, "basketball": 1}` and decodes `{0: "person", 1: "ball", 2: "object"}`.
* **Impact:** `"sheep"` is not in `class_map`, so every detected sheep is assigned `class_id = 2` and labeled `"object"`. Arbitrary user prompts break immediately.
* **Fix in VISTA:** Build a dynamic per-session/per-query label registry in `ObjectRegistry` preserving exact normalized class labels from Grounding DINO.

### Bug 3 — Unused Re-ID Confirmation Constants & Stale `local_to_global` Mapping
* **Where:** Notebook defines `REID_MAX_AGE = 90`, `REID_MIN_SIMILARITY = 0.78`, `REID_MIN_MARGIN = 0.05`, `REID_CONFIRM_FRAMES = 2`, and `LOCAL_ID_MAX_GAP = 5` — **none of which are actually used** in `find_reidentification` or `run_memory_tracking`.
* **Observed flaws:**
  * `TrackMemory.recovery_hits` is initialized to `0` and reset in `update()`, never incremented or checked (`REID_CONFIRM_FRAMES` is dead code).
  * `find_reidentification` instead uses `MIN_REID_SIMILARITY = 0.75` and `MAX_MEMORY_FRAMES = 90`.
  * `local_to_global` is never pruned when tracks expire or exceed `LOCAL_ID_MAX_GAP`. If ByteTrack drops and reuses a `local_id`, or holds it across a long occlusion gap, the stale mapping silently trusts the old `gid` without re-verifying appearance/motion.
  * An already-mapped `local_id` appearing later in the `tracked.xyxy` loop could collide with a `gid` just re-acquired by an earlier detection in the same frame if not pre-reserved.
* **Fix in VISTA:** Explicit `ObjectRegistry` mapping (`global_id <-> sam2_obj_id <-> bytetrack_id`), active-ID reservation before re-ID, spatial/motion gating + class consistency + appearance similarity + multi-frame confirmation (`recovery_hits >= confirm_frames`).

### Bug 4 — Unconditional Track Deletion After 90 Frames (`MAX_MEMORY_FRAMES`)
* **Where:** `TrackMemoryBank.mark_unseen` executes `del self.tracks[gid]` when `frame_idx - track.last_seen_frame > MAX_MEMORY_FRAMES`.
* **Impact:** Objects occluded for more than ~3.6 seconds (at 25 fps) are permanently deleted and forced to get a brand-new `global_id` upon reappearance.
* **Fix in VISTA:** Keep archived/lost track signatures in a bounded dormant pool (or SQLite/memory bank) rather than deleting immediately after 90 frames, while distinguishing `ACTIVE`, `LOST`, and `ARCHIVED` states.

### Bug 5 — Re-Identification Ignores Spatial & Motion Consistency
* **Where:** `find_reidentification` ranks candidates solely by DINOv2 `cosine_similarity(reference, embedding)` with `MIN_REID_MARGIN = 0.05`.
* **Impact:** In scenes with visually similar objects (e.g., multiple sheep), cosine similarities cluster closely; the margin check either rejects valid recoveries or swaps identities across opposite sides of the frame.
* **Fix in VISTA:** Combine class consistency + appearance cosine similarity + spatial distance / velocity-predicted box plausibility + time-since-last-seen decay.

### Bug 6 — Duplicate `get_embedding` & Missing Small-Crop Guard
* **Where:** `get_embedding` is defined twice. The second definition overwrites the first and removes the `if crop.size[0] < 2 or crop.size[1] < 2` guard, while `crop_bbox` can emit a `1x1` crop.
* **Fix in VISTA:** Single unified `DINOv2Embedder` with minimum crop clamping/guard and safe fallback when a box is degenerate.

### Bug 7 — Per-Frame `uint8` Depth Normalization & Inverted Disparity Interpretation
* **Where:** `estimate_relative_3d` reads `depth_result["depth"]` (which HuggingFace's depth-estimation pipeline min-max normalizes per frame to `0..255` PIL `L`) and plugs `z = np.median(region)` directly into `(u - cx) * z / fx`.
* **Impact:**
  1. Per-frame `0..255` rescaling causes apparent `relative_z` to jump whenever unrelated near/far objects enter or leave the frame.
  2. Depth Anything V2 predicts relative *disparity* (higher values = closer to camera), not metric distance $Z$.
* **Fix in VISTA:** Inspect raw `predicted_depth` tensor, convert cleanly with documented relative depth semantics, sample inside the segmentation mask (reducing background bleed), and clearly label all 3D values as **relative / uncalibrated**.

### Bug 8 — Colab/CUDA Coupling & Module Global State
* **Where:** `google.colab.files.upload()`, `/content/*` paths, `"cuda" if torch.cuda.is_available() else "cpu"`, `device_id = 0 if ... else -1`, global `tracker` and `memory_bank`.
* **Fix in VISTA:** Replace with FastAPI + SQLite + local filesystem + `DeviceManager` targeting Apple Silicon MPS with CPU fallback.

---

## 3. Hardware & MPS Risk Assessment (Apple M1, 8 GB Unified Memory)

1. **Unified Memory Budget (8 GB):** Holding SAM 2 + Grounding DINO Base + DINOv2 Small + Depth Anything V2 Small + macOS + Next.js simultaneously in memory risks swapping or OOM.
   * **Mitigation:** Centralized `ModelManager` with lazy loading, `torch.inference_mode()`, single active inference lock, explicit unloading (`gc.collect()` + `torch.mps.empty_cache()`) when swapping heavy engines, and `SAM 2.1 Tiny` / `Small` checkpoints by default.
2. **SAM 2 Video Frame Offloading:** Official SAM 2 video predictor supports `offload_video_to_cpu=True` and `offload_state_to_cpu=True`, preventing MPS memory fragmentation across long videos.
3. **Python 3.13 Wheel Risks:** System default Python is `3.13.12`. Using an isolated `Python 3.11` environment via `uv` avoids missing prebuilt ARM64 wheels for CV dependencies.
4. **MPS Op Compatibility:** Avoid CUDA `autocast`; verify each model on MPS and gracefully fall back to CPU on any unsupported op (`PYTORCH_ENABLE_MPS_FALLBACK=1` where needed, plus explicit CPU fallback in `DeviceManager`).
