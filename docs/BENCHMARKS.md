# VISTA — Benchmark & Validation Report

## 1. Test Setup & Hardware

* **Machine:** MacBook with Apple M1 (`arm64`), `8 GB` Unified Memory (`5,461.34 MB` PyTorch `mps_recommended_max_mb`)
* **OS:** macOS `26.6.2`
* **Python Environment:** Python `3.11.11` (`backend/.venv`)
* **Core Package Versions (Verified):**
  * `torch==2.7.1`, `torchvision==0.22.1` (MPS verified)
  * `sam2==1.1.0` (`sam2.1_hiera_tiny.pt`, config `configs/sam2.1/sam2.1_hiera_t.yaml`)
  * `transformers==4.57.6` (`IDEA-Research/grounding-dino-base`, `facebook/dinov2-small`, `depth-anything/Depth-Anything-V2-Small-hf`)
  * `trackers==2.4.0` (`ByteTrackTracker`), `supervision==0.27.0.post2`, `opencv-python==4.11.0.86`
* **Test Input Status:** No user basketball/sheep videos were present in `test_videos/` at benchmark time, so validation ran on a reproducible synthetic multi-object occlusion clip ([occlusion_reid_clip.mp4](file:///Users/vedantsagwal/Vista/test_videos/occlusion_reid_clip.mp4): `480×320`, `20` frames, `15.0 FPS`, 2 moving objects with temporary occluder bar) alongside the automated test suites.

---

## 2. Automated Test Suite Results (After Final Edits)

* **Backend `pytest` Suite (`backend/tests/`, Apple Silicon MPS):** **`10 passed` in `89.22s`**
  * `test_project_crud_and_video_upload` — PASSED
  * `test_segmentation_points_propagate_and_delete` — PASSED
  * `test_persistence_resume_rename_and_full_export` — PASSED
  * `test_device_manager_diagnostics` — PASSED
  * `test_mask_geometry_helpers` — PASSED
  * `test_sam2_multi_object_prompts_and_propagation` — PASSED (IoU > 0.75 vs ground truth on point + box prompts, forward/backward propagation, mid-session deletion)
  * `test_object_registry_explicit_mapping_and_stale_gap` — PASSED
  * `test_dynamic_class_mapper_preserves_arbitrary_labels` — PASSED
  * `test_memory_bank_spatial_gating_and_multiframe_reid` — PASSED (multi-frame confirmation, spatial gating, `LOST → DORMANT` preservation > 90 frames, active-ID exclusion)
  * `test_depth_engine_prefers_mask_interior_over_bbox_background` — PASSED
* **Frontend Unit Tests & Production Build:**
  * `npm run test:coords` ([coordinates.test.ts](file:///Users/vedantsagwal/Vista/frontend/src/lib/coordinates.test.ts)) — **`2 passed`**
  * `npm run build` (`next build`) — **Compiled & type-checked cleanly (`4/4` static pages)**

---

## 3. End-to-End Apple Silicon MPS Benchmark (`benchmark_vista.py`)

Command:
```bash
PYTHONPATH=backend backend/.venv/bin/python backend/scripts/benchmark_vista.py
```

### Measured Timings & Throughput (`480×320`, 20 frames, 2 objects, MPS)

| Stage / Operation | Measured Time (sec) | Measured Throughput (FPS) |
| :--- | :---: | :---: |
| Frame extraction (OpenCV JPEG cache) | `0.029 s` | `689.7 FPS` (I/O) |
| Model load — Grounding DINO Base | `7.054 s` | — |
| Model load — DINOv2 Small | `1.013 s` | — |
| Model load — SAM 2.1 Tiny | `0.621 s` | — |
| Model load — Depth Anything V2 Small | `2.377 s` | — |
| Grounding DINO inference (20 frames) | `172.041 s` | `0.12 FPS` |
| ByteTrack + DINOv2 + TrackMemoryBank | `2.241 s` | `8.92 FPS` |
| SAM 2 propagation (forward + backward) | `186.789 s` | `0.11 FPS` |
| Depth Anything V2 Small (1 map/frame, 20 frames) | `12.535 s` | `1.60 FPS` |
| Full export bundle (H.264 MP4 + ZIP + CSV + JSONs) | `1.943 s` | — |

### Measured Memory Footprint (8 GB Apple M1)

| Pipeline Stage | Peak Process RSS (MB) | MPS Driver Allocated (MB) |
| :--- | :---: | :---: |
| Stage 1 (Grounding DINO + DINOv2) | `512.84 MB` | `3,543.84 MB` |
| Stage 2 (SAM 2 Propagation) | `1,058.33 MB` | `7,697.69 MB` |
| Stage 3 (Depth Anything V2 Small) | `1,058.33 MB` | `7,327.39 MB` |

### Observed Tracking Metrics (`occlusion_reid_clip.mp4`)
* **Global Objects Tracked:** `2` (`total_observations = 40` across `20` frames; `100%` frame coverage for both objects)
* **Re-ID Recoveries Triggered:** `0` (because `ByteTrackTracker` with `lost_track_buffer=30` retained the short 4-frame occlusion directly; long-gap re-ID beyond `lost_track_buffer` / `local_id_max_gap=5` is verified separately in `test_memory_bank_spatial_gating_and_multiframe_reid`)
* **Export Artifacts Generated:** `6` (`annotated.mp4`, `masks.zip`, `trajectories.csv`, `objects_metadata.json`, `trajectories_3d.json`, `project_metadata.json`)

---

## 4. Failure Cases, Bottlenecks & Limitations

1. **Grounding DINO Throughput (`0.12 FPS` on M1 MPS):** Running `grounding-dino-base` on every frame is the largest wall-clock bottleneck (~8.6s/frame). **Recommended workflow:** use `"Find on Frame"` on a keyframe and let SAM 2 propagate, or increase `frame_stride` (`2–5`) during `Auto-Track`.
2. **SAM 2 Memory Attention Growth Across Frames:** Even with 1024-token query chunking and per-frame `torch.mps.empty_cache()`, PyTorch's MPS driver pool rises to ~`7.7 GB` during multi-object propagation on an 8 GB Mac. Close unused apps during long propagation runs and use the **Free RAM** button between sessions.
3. **Relative Monocular Depth Only:** `Depth Anything V2 Small` outputs uncalibrated relative inverse depth (`is_calibrated_metric: false`). Values reflect relative depth ordering rather than metric meters.
4. **Pending Real-World Video Validation:** Once you place your basketball passing and sheep videos into `test_videos/`, run:
   ```bash
   PYTHONPATH=backend backend/.venv/bin/python backend/scripts/benchmark_vista.py \
     --video test_videos/<your_video>.mp4 --prompt "person. basketball."
   ```
   to measure real-footage ID switches and occlusion recovery counts.
