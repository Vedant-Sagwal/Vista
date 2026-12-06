"""Shared ObjectRegistry coordinating SAM 2, ByteTrack, MemoryBank, and Depth IDs.

Ensures that SAM 2 object IDs, ByteTrack local IDs, and persistent global IDs
are NEVER assumed to be identical or interchangeable.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# High-contrast, colorblind-friendly object palette (hex RGB)
OBJECT_PALETTE: tuple[str, ...] = (
    "#22C55E",  # emerald
    "#38BDF8",  # sky
    "#F59E0B",  # amber
    "#EC4899",  # pink
    "#A855F7",  # violet
    "#EF4444",  # red
    "#14B8A6",  # teal
    "#EAB308",  # yellow
    "#6366F1",  # indigo
    "#FB923C",  # orange
    "#84CC16",  # lime
    "#06B6D4",  # cyan
)


def color_for_global_id(global_id: int) -> str:
    """Return a deterministic display color for a persistent global ID."""
    return OBJECT_PALETTE[(max(1, global_id) - 1) % len(OBJECT_PALETTE)]


@dataclass
class RegisteredObject:
    """In-memory descriptor for a globally tracked object in a project."""

    global_id: int
    label: str
    color: str
    sam2_obj_id: int | None = None
    bytetrack_id: int | None = None
    state: str = "ACTIVE"
    first_seen_frame: int | None = None
    last_seen_frame: int | None = None
    mean_confidence: float = 0.0
    appearance_samples: int = 0
    _conf_sum: float = field(default=0.0, repr=False)
    _conf_count: int = field(default=0, repr=False)

    def record_observation(self, frame_idx: int, confidence: float, state: str = "ACTIVE") -> None:
        """Update frame bounds and running mean confidence."""
        if self.first_seen_frame is None or frame_idx < self.first_seen_frame:
            self.first_seen_frame = frame_idx
        if self.last_seen_frame is None or frame_idx > self.last_seen_frame:
            self.last_seen_frame = frame_idx
        if confidence > 0:
            self._conf_sum += float(confidence)
            self._conf_count += 1
            self.mean_confidence = round(self._conf_sum / self._conf_count, 4)
        self.state = state


class ObjectRegistry:
    """Explicit bidirectional mapping across global, SAM 2, and ByteTrack IDs."""

    def __init__(self, next_global_id: int = 1) -> None:
        self._objects: dict[int, RegisteredObject] = {}
        self._sam2_to_global: dict[int, int] = {}
        self._bytetrack_to_global: dict[int, int] = {}
        self._bytetrack_last_frame: dict[int, int] = {}
        self._next_global_id = max(1, next_global_id)
        self._next_sam2_id = 1

    @classmethod
    def from_rows(cls, rows: list[dict]) -> "ObjectRegistry":
        """Rehydrate an ObjectRegistry from SQLite `objects` rows."""
        max_gid = 0
        max_sam2 = 0
        for r in rows:
            max_gid = max(max_gid, int(r["global_id"]))
            if r.get("sam2_obj_id") is not None:
                max_sam2 = max(max_sam2, int(r["sam2_obj_id"]))

        registry = cls(next_global_id=max_gid + 1)
        registry._next_sam2_id = max_sam2 + 1
        for r in rows:
            gid = int(r["global_id"])
            sam2_id = int(r["sam2_obj_id"]) if r.get("sam2_obj_id") is not None else None
            bt_id = int(r["bytetrack_id"]) if r.get("bytetrack_id") is not None else None
            obj = RegisteredObject(
                global_id=gid,
                label=str(r["label"]),
                color=str(r["color"]),
                sam2_obj_id=sam2_id,
                bytetrack_id=bt_id,
                state=str(r.get("state", "ACTIVE")),
                first_seen_frame=r.get("first_seen_frame"),
                last_seen_frame=r.get("last_seen_frame"),
                mean_confidence=float(r.get("mean_confidence") or 0.0),
                appearance_samples=int(r.get("appearance_samples") or 0),
            )
            registry._objects[gid] = obj
            if sam2_id is not None:
                registry._sam2_to_global[sam2_id] = gid
            if bt_id is not None:
                registry._bytetrack_to_global[bt_id] = gid
        return registry

    def create_object(
        self,
        label: str = "object",
        assign_sam2_id: bool = True,
        global_id: int | None = None,
    ) -> RegisteredObject:
        """Register a new persistent object and optionally allocate a SAM 2 ID."""
        if global_id is None:
            gid = self._next_global_id
            self._next_global_id += 1
        else:
            gid = int(global_id)
            self._next_global_id = max(self._next_global_id, gid + 1)

        sam2_id: int | None = None
        if assign_sam2_id:
            sam2_id = self._next_sam2_id
            self._next_sam2_id += 1
            self._sam2_to_global[sam2_id] = gid

        obj = RegisteredObject(
            global_id=gid,
            label=label.strip() or "object",
            color=color_for_global_id(gid),
            sam2_obj_id=sam2_id,
        )
        self._objects[gid] = obj
        return obj

    def ensure_sam2_id(self, global_id: int) -> int:
        """Ensure an existing global object has a valid SAM 2 object ID."""
        obj = self._objects[global_id]
        if obj.sam2_obj_id is None:
            sam2_id = self._next_sam2_id
            self._next_sam2_id += 1
            obj.sam2_obj_id = sam2_id
            self._sam2_to_global[sam2_id] = global_id
        return obj.sam2_obj_id

    def get(self, global_id: int) -> RegisteredObject | None:
        return self._objects.get(global_id)

    def all_objects(self) -> list[RegisteredObject]:
        return [self._objects[k] for k in sorted(self._objects)]

    def global_for_sam2(self, sam2_obj_id: int) -> int | None:
        return self._sam2_to_global.get(sam2_obj_id)

    def bind_bytetrack(self, bytetrack_id: int, global_id: int, frame_idx: int) -> None:
        """Bind a short-term ByteTrack ID to a global ID, clearing stale bindings."""
        prev_gid = self._bytetrack_to_global.get(bytetrack_id)
        if prev_gid is not None and prev_gid != global_id and prev_gid in self._objects:
            if self._objects[prev_gid].bytetrack_id == bytetrack_id:
                self._objects[prev_gid].bytetrack_id = None

        obj = self._objects[global_id]
        if obj.bytetrack_id is not None and obj.bytetrack_id != bytetrack_id:
            old_bt = obj.bytetrack_id
            if self._bytetrack_to_global.get(old_bt) == global_id:
                del self._bytetrack_to_global[old_bt]

        obj.bytetrack_id = bytetrack_id
        self._bytetrack_to_global[bytetrack_id] = global_id
        self._bytetrack_last_frame[bytetrack_id] = frame_idx

    def resolve_bytetrack(
        self,
        bytetrack_id: int,
        frame_idx: int,
        max_gap: int = 5,
    ) -> int | None:
        """Return mapped global_id only if ByteTrack gap <= `max_gap`; else invalidate."""
        gid = self._bytetrack_to_global.get(bytetrack_id)
        if gid is None or gid not in self._objects:
            self._bytetrack_to_global.pop(bytetrack_id, None)
            return None

        last_frame = self._bytetrack_last_frame.get(bytetrack_id, frame_idx)
        if frame_idx - last_frame > max_gap:
            # Do not blindly trust stale ByteTrack ID across long occlusions
            self.unbind_bytetrack(bytetrack_id)
            return None
        return gid

    def unbind_bytetrack(self, bytetrack_id: int) -> None:
        gid = self._bytetrack_to_global.pop(bytetrack_id, None)
        self._bytetrack_last_frame.pop(bytetrack_id, None)
        if gid is not None and gid in self._objects:
            if self._objects[gid].bytetrack_id == bytetrack_id:
                self._objects[gid].bytetrack_id = None

    def remove_object(self, global_id: int) -> RegisteredObject | None:
        obj = self._objects.pop(global_id, None)
        if obj is None:
            return None
        if obj.sam2_obj_id is not None:
            self._sam2_to_global.pop(obj.sam2_obj_id, None)
        if obj.bytetrack_id is not None:
            self._bytetrack_to_global.pop(obj.bytetrack_id, None)
            self._bytetrack_last_frame.pop(obj.bytetrack_id, None)
        return obj
