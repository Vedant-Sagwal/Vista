"use client";

import React from "react";
import { Box, Layers, Sparkles } from "lucide-react";
import { Badge, Button } from "@/components/ui/primitives";
import type {
  ObjectTrajectoryOut,
  ObservationOut,
  TrackedObjectOut,
} from "@/lib/types";

interface RightInspectorProps {
  selectedObject: TrackedObjectOut | null;
  currentObservation: ObservationOut | null;
  trajectories: ObjectTrajectoryOut[];
  frameWidth: number;
  frameHeight: number;
  isBusy: boolean;
  onEnrich3D: () => void;
}

export function RightInspector({
  selectedObject,
  currentObservation,
  trajectories,
  frameWidth,
  frameHeight,
  isBusy,
  onEnrich3D,
}: RightInspectorProps) {
  const selectedTrajectory = selectedObject
    ? trajectories.find((t) => t.global_id === selectedObject.global_id)
    : trajectories[0];

  const points2d = (selectedTrajectory?.points || []).filter(
    (p) => p.center_x !== null && p.center_y !== null,
  );
  const pointsZ = (selectedTrajectory?.points || []).filter(
    (p) => p.rel_z !== null,
  );

  const minZ = pointsZ.length
    ? Math.min(...pointsZ.map((p) => p.rel_z as number))
    : 0;
  const maxZ = pointsZ.length
    ? Math.max(...pointsZ.map((p) => p.rel_z as number))
    : 1;

  return (
    <aside className="w-80 shrink-0 border-l border-[#222834] bg-[#101319] flex flex-col overflow-y-auto">
      <div className="px-3 py-2.5 border-b border-[#222834] flex items-center justify-between">
        <span className="text-xs font-semibold uppercase tracking-wider text-slate-300">
          Inspector
        </span>
        <Button
          size="sm"
          variant="secondary"
          onClick={onEnrich3D}
          disabled={isBusy}
          title="Extract DINOv2 embeddings & once-per-frame Depth Anything V2 3D trajectories"
        >
          <Sparkles className="h-3.5 w-3.5 text-sky-400" />
          Compute 3D &amp; Re-ID
        </Button>
      </div>

      {!selectedObject ? (
        <div className="p-4 text-xs text-slate-400 space-y-2">
          <p>Select an object in the left sidebar or canvas to inspect its IDs, segmentation mask, appearance bank, and relative 3D coordinates.</p>
        </div>
      ) : (
        <div className="p-3 space-y-4">
          {/* Identity Summary */}
          <div className="rounded-md border border-[#222834] bg-[#141820] p-3 space-y-2">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <span
                  className="h-3 w-3 rounded-full"
                  style={{ backgroundColor: selectedObject.color }}
                />
                <span className="text-sm font-semibold text-slate-100">
                  Global #{selectedObject.global_id} — {selectedObject.label}
                </span>
              </div>
              <Badge>{selectedObject.state}</Badge>
            </div>

            <div className="grid grid-cols-2 gap-2 pt-1 text-[11px]">
              <div className="rounded bg-[#0d1016] px-2 py-1.5">
                <div className="text-slate-500">SAM 2 ID</div>
                <div className="font-mono text-slate-200">
                  {selectedObject.sam2_obj_id ?? "—"}
                </div>
              </div>
              <div className="rounded bg-[#0d1016] px-2 py-1.5">
                <div className="text-slate-500">ByteTrack ID</div>
                <div className="font-mono text-slate-200">
                  {selectedObject.bytetrack_id ?? "—"}
                </div>
              </div>
              <div className="rounded bg-[#0d1016] px-2 py-1.5">
                <div className="text-slate-500">Mean Confidence</div>
                <div className="font-mono text-slate-200">
                  {selectedObject.mean_confidence > 0
                    ? `${(selectedObject.mean_confidence * 100).toFixed(1)}%`
                    : "—"}
                </div>
              </div>
              <div className="rounded bg-[#0d1016] px-2 py-1.5">
                <div className="text-slate-500">DINOv2 Samples</div>
                <div className="font-mono text-slate-200">
                  {selectedObject.appearance_samples}
                </div>
              </div>
              <div className="rounded bg-[#0d1016] px-2 py-1.5 col-span-2">
                <div className="text-slate-500">Frame Span</div>
                <div className="font-mono text-slate-200">
                  {selectedObject.first_seen_frame ?? "—"} →{" "}
                  {selectedObject.last_seen_frame ?? "—"}
                </div>
              </div>
            </div>
          </div>

          {/* Current Frame Mask & Relative 3D */}
          <div className="rounded-md border border-[#222834] bg-[#141820] p-3 space-y-2">
            <div className="flex items-center justify-between text-xs font-medium text-slate-200">
              <span className="flex items-center gap-1.5">
                <Layers className="h-3.5 w-3.5 text-sky-400" />
                Current Frame State
              </span>
              {currentObservation?.has_mask ? (
                <Badge className="text-emerald-300 border-emerald-500/30">
                  {currentObservation.mask_area.toLocaleString()} px
                </Badge>
              ) : (
                <Badge>No mask</Badge>
              )}
            </div>

            {currentObservation?.bbox ? (
              <div className="font-mono text-[11px] text-slate-400">
                Box: [{currentObservation.bbox.map((v) => Math.round(v)).join(", ")}]
              </div>
            ) : (
              <div className="text-[11px] text-slate-500">Not observed on this frame.</div>
            )}

            <div className="pt-2 border-t border-[#202633] space-y-1.5">
              <div className="flex items-center justify-between">
                <span className="flex items-center gap-1.5 text-xs font-medium text-slate-200">
                  <Box className="h-3.5 w-3.5 text-amber-400" />
                  Spatial Position
                </span>
                <Badge className="text-amber-300 border-amber-500/30 bg-amber-500/10">
                  Relative / Uncalibrated
                </Badge>
              </div>
              {currentObservation?.rel_z !== null &&
              currentObservation?.rel_z !== undefined ? (
                <div className="grid grid-cols-3 gap-1.5 font-mono text-[11px]">
                  <div className="rounded bg-[#0d1016] px-2 py-1">
                    <span className="text-slate-500">X </span>
                    <span>{currentObservation.rel_x?.toFixed(2)}</span>
                  </div>
                  <div className="rounded bg-[#0d1016] px-2 py-1">
                    <span className="text-slate-500">Y </span>
                    <span>{currentObservation.rel_y?.toFixed(2)}</span>
                  </div>
                  <div className="rounded bg-[#0d1016] px-2 py-1">
                    <span className="text-slate-500">Z~ </span>
                    <span>{currentObservation.rel_z?.toFixed(2)}</span>
                  </div>
                </div>
              ) : (
                <div className="text-[11px] text-slate-500">
                  Run &ldquo;Compute 3D &amp; Re-ID&rdquo; or Auto-Track to populate relative depth.
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* 2D + Relative Depth Trajectory Plots */}
      <div className="px-3 pb-4 space-y-3">
        <div className="rounded-md border border-[#222834] bg-[#141820] p-2.5">
          <div className="mb-1.5 flex items-center justify-between text-[11px] text-slate-300">
            <span>Image-Space Trajectory (2D)</span>
            <span className="font-mono text-slate-500">{points2d.length} pts</span>
          </div>
          <svg
            viewBox={`0 0 ${Math.max(100, frameWidth)} ${Math.max(100, frameHeight)}`}
            className="w-full h-32 rounded bg-[#0a0c10] border border-[#1d222c]"
          >
            {trajectories.map((traj) => {
              const pts = traj.points
                .filter((p) => p.center_x !== null && p.center_y !== null)
                .map((p) => `${p.center_x},${p.center_y}`)
                .join(" ");
              if (!pts) return null;
              const isFocus =
                !selectedObject || traj.global_id === selectedObject.global_id;
              return (
                <polyline
                  key={traj.global_id}
                  fill="none"
                  stroke={traj.color}
                  strokeOpacity={isFocus ? 0.95 : 0.25}
                  strokeWidth={Math.max(2, frameWidth / 220)}
                  points={pts}
                />
              );
            })}
          </svg>
        </div>

        <div className="rounded-md border border-[#222834] bg-[#141820] p-2.5">
          <div className="mb-1.5 flex items-center justify-between text-[11px] text-slate-300">
            <span>Relative Depth Profile (Z~)</span>
            <span className="font-mono text-slate-500">{pointsZ.length} pts</span>
          </div>
          <svg
            viewBox="0 0 240 70"
            className="w-full h-20 rounded bg-[#0a0c10] border border-[#1d222c]"
          >
            {pointsZ.length > 1 && (
              <polyline
                fill="none"
                stroke={selectedTrajectory?.color || "#38bdf8"}
                strokeWidth="2"
                points={pointsZ
                  .map((p, i) => {
                    const x = (i / Math.max(1, pointsZ.length - 1)) * 230 + 5;
                    const normZ =
                      maxZ > minZ
                        ? ((p.rel_z as number) - minZ) / (maxZ - minZ)
                        : 0.5;
                    const y = 62 - normZ * 54;
                    return `${x.toFixed(1)},${y.toFixed(1)}`;
                  })
                  .join(" ")}
              />
            )}
          </svg>
        </div>
      </div>
    </aside>
  );
}
