"""Unit tests for ObjectRegistry, TrackMemoryBank re-ID, DynamicClassMapper, and DepthEngine."""

from __future__ import annotations

import numpy as np
import torch

from app.core.object_registry import ObjectRegistry
from app.engines.depth_engine import DepthEngine
from app.engines.tracker import DynamicClassMapper, TrackMemoryBank


def _unit_vec(seed: int, dim: int = 384) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(dim, generator=g)
    return v / v.norm()


def test_object_registry_explicit_mapping_and_stale_gap() -> None:
    reg = ObjectRegistry()
    o1 = reg.create_object(label="sheep", assign_sam2_id=True)
    o2 = reg.create_object(label="basketball", assign_sam2_id=True)

    assert o1.global_id == 1
    assert o2.global_id == 2
    assert o1.color != o2.color

    # Explicit ByteTrack binding (distinct local ID 42 != global_id 1)
    reg.bind_bytetrack(bytetrack_id=42, global_id=o1.global_id, frame_idx=10)
    assert reg.resolve_bytetrack(42, frame_idx=12, max_gap=5) == 1

    # Gap > max_gap invalidates stale local ID instead of trusting it blindly
    assert reg.resolve_bytetrack(42, frame_idx=20, max_gap=5) is None


def test_dynamic_class_mapper_preserves_arbitrary_labels() -> None:
    mapper = DynamicClassMapper()
    sheep_id = mapper.get_id("Sheep")
    ball_id = mapper.get_id("basketball")
    assert sheep_id != ball_id
    assert mapper.get_name(sheep_id) == "sheep"
    assert mapper.get_name(ball_id) == "basketball"


def test_memory_bank_spatial_gating_and_multiframe_reid() -> None:
    bank = TrackMemoryBank(
        lost_to_dormant_frames=90,
        max_reid_age=300,
        min_reid_similarity=0.75,
        min_reid_margin=0.05,
        confirm_frames=2,
        strong_similarity_bypass=0.95,
    )
    emb_a = _unit_vec(1)
    emb_b = _unit_vec(2)
    # Slightly noisy observation of A (~0.88 cosine similarity)
    emb_a_noisy = emb_a * 0.88 + _unit_vec(99) * 0.47
    emb_a_noisy = emb_a_noisy / emb_a_noisy.norm()

    bank.register_track(1, "sheep", [100, 100, 160, 160], emb_a, frame_idx=0, confidence=0.9)
    bank.register_track(2, "sheep", [500, 100, 560, 160], emb_b, frame_idx=0, confidence=0.9)

    # Mark both unseen past 100 frames (past old 90-frame deletion limit!)
    for f in range(1, 110):
        bank.mark_unseen(f, visible_global_ids=set())

    # Neither track was deleted — transitioned to DORMANT cleanly
    assert 1 in bank.tracks and bank.tracks[1].state == "DORMANT"
    assert 2 in bank.tracks and bank.tracks[2].state == "DORMANT"

    # First re-ID frame (requires confirm_frames=2 for 0.88 similarity)
    match_1 = bank.match_or_confirm_reid(
        local_id=77,
        class_name="sheep",
        bbox=[110, 105, 170, 165],
        embedding=emb_a_noisy,
        frame_idx=110,
        frame_diag=1000.0,
        used_global_ids=set(),
    )
    assert match_1 is None

    # Second consecutive frame confirms identity 1
    match_2 = bank.match_or_confirm_reid(
        local_id=77,
        class_name="sheep",
        bbox=[112, 106, 172, 166],
        embedding=emb_a_noisy,
        frame_idx=111,
        frame_diag=1000.0,
        used_global_ids=set(),
    )
    assert match_2 == 1

    # Active-ID exclusion prevents matching an already-used global ID
    blocked = bank.match_or_confirm_reid(
        local_id=88,
        class_name="sheep",
        bbox=[112, 106, 172, 166],
        embedding=emb_a,
        frame_idx=112,
        frame_diag=1000.0,
        used_global_ids={1},
    )
    assert blocked is None


def test_depth_engine_prefers_mask_interior_over_bbox_background() -> None:
    # Background depth = 100.0, foreground circle inside box = 12.0
    depth_map = np.full((100, 100), 100.0, dtype=np.float32)
    mask = np.zeros((100, 100), dtype=bool)
    mask[35:45, 35:45] = True  # small foreground object inside a large bbox [20, 20, 80, 80]
    depth_map[mask] = 12.0

    coords_bbox = DepthEngine.extract_object_3d(depth_map, bbox=[20, 20, 80, 80], mask=None)
    coords_mask = DepthEngine.extract_object_3d(depth_map, bbox=[20, 20, 80, 80], mask=mask)
    assert coords_bbox is not None and coords_mask is not None
    assert coords_bbox[2] == 100.0  # background dominated the loose box
    assert coords_mask[2] == 12.0   # mask isolated the foreground object cleanly
