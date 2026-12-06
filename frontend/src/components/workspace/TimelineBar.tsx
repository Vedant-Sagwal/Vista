"use client";

import React from "react";
import {
  ChevronLeft,
  ChevronRight,
  Pause,
  Play,
  SkipBack,
  XCircle,
} from "lucide-react";
import { Button } from "@/components/ui/primitives";
import type { JobOut, TrackedObjectOut } from "@/lib/types";

interface TimelineBarProps {
  frameIdx: number;
  frameCount: number;
  fps: number;
  isPlaying: boolean;
  objects: TrackedObjectOut[];
  lanes: Record<string, number[]>;
  activeJob: JobOut | null;
  onSeek: (frame: number) => void;
  onTogglePlay: () => void;
  onCancelJob: (jobId: string) => void;
}

function formatTimecode(frame: number, fps: number): string {
  const safeFps = fps > 0 ? fps : 25;
  const sec = frame / safeFps;
  const mins = Math.floor(sec / 60);
  const rem = sec % 60;
  return `${String(mins).padStart(2, "0")}:${rem.toFixed(2).padStart(5, "0")}`;
}

export function TimelineBar({
  frameIdx,
  frameCount,
  fps,
  isPlaying,
  objects,
  lanes,
  activeJob,
  onSeek,
  onTogglePlay,
  onCancelJob,
}: TimelineBarProps) {
  const maxFrame = Math.max(0, frameCount - 1);

  return (
    <footer className="border-t border-[#222834] bg-[#101319] px-3 py-2 space-y-2">
      {/* Live job progress bar */}
      {activeJob && activeJob.status === "running" && (
        <div className="flex items-center gap-3 rounded border border-sky-500/30 bg-sky-500/10 px-2.5 py-1.5 text-xs">
          <div className="flex-1 space-y-1">
            <div className="flex items-center justify-between text-[11px]">
              <span className="font-medium text-sky-200">{activeJob.operation}</span>
              <span className="font-mono text-sky-300">
                {activeJob.current_frame} / {activeJob.total_frames} (
                {activeJob.progress_pct.toFixed(0)}%)
                {activeJob.fps > 0 ? ` · ${activeJob.fps.toFixed(2)} fps` : ""}
              </span>
            </div>
            <div className="h-1.5 w-full overflow-hidden rounded bg-[#0c1118]">
              <div
                className="h-full bg-sky-400 transition-all duration-150"
                style={{ width: `${Math.min(100, activeJob.progress_pct)}%` }}
              />
            </div>
          </div>
          <Button
            size="sm"
            variant="danger"
            onClick={() => onCancelJob(activeJob.job_id)}
          >
            <XCircle className="h-3.5 w-3.5" />
            Cancel
          </Button>
        </div>
      )}

      {/* Playback controls + frame scrubber */}
      <div className="flex items-center gap-3">
        <div className="flex items-center gap-1">
          <Button
            size="sm"
            variant="secondary"
            onClick={() => onSeek(0)}
            disabled={frameCount === 0}
            title="Jump to start"
          >
            <SkipBack className="h-3.5 w-3.5" />
          </Button>
          <Button
            size="sm"
            variant="secondary"
            onClick={() => onSeek(Math.max(0, frameIdx - 1))}
            disabled={frameIdx <= 0}
            title="Previous frame"
          >
            <ChevronLeft className="h-3.5 w-3.5" />
          </Button>
          <Button
            size="sm"
            variant="primary"
            onClick={onTogglePlay}
            disabled={frameCount <= 1}
          >
            {isPlaying ? (
              <Pause className="h-3.5 w-3.5" />
            ) : (
              <Play className="h-3.5 w-3.5" />
            )}
          </Button>
          <Button
            size="sm"
            variant="secondary"
            onClick={() => onSeek(Math.min(maxFrame, frameIdx + 1))}
            disabled={frameIdx >= maxFrame}
            title="Next frame"
          >
            <ChevronRight className="h-3.5 w-3.5" />
          </Button>
        </div>

        <input
          type="range"
          min={0}
          max={maxFrame}
          value={frameIdx}
          onChange={(e) => onSeek(Number(e.target.value))}
          className="flex-1 accent-sky-400 cursor-pointer"
        />

        <div className="font-mono text-[11px] text-slate-300 shrink-0">
          Frame {frameIdx} / {maxFrame} · {formatTimecode(frameIdx, fps)}
        </div>
      </div>

      {/* Per-object track lanes */}
      {objects.length > 0 && frameCount > 0 && (
        <div className="max-h-20 overflow-y-auto space-y-1 pt-1 border-t border-[#1b202b]">
          {objects.map((obj) => {
            const frames = lanes[String(obj.global_id)] || [];
            return (
              <div key={obj.global_id} className="flex items-center gap-2 text-[10px]">
                <span className="w-24 truncate text-slate-400">
                  #{obj.global_id} {obj.label}
                </span>
                <div className="relative h-2 flex-1 rounded bg-[#0a0c10] overflow-hidden">
                  {frames.map((f) => (
                    <span
                      key={f}
                      className="absolute top-0 bottom-0"
                      style={{
                        left: `${(f / Math.max(1, frameCount)) * 100}%`,
                        width: `${Math.max(1.2, 100 / Math.max(1, frameCount))}%`,
                        backgroundColor: obj.color,
                        opacity: 0.75,
                      }}
                    />
                  ))}
                  <span
                    className="absolute top-0 bottom-0 w-0.5 bg-white"
                    style={{
                      left: `${(frameIdx / Math.max(1, maxFrame)) * 100}%`,
                    }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      )}
    </footer>
  );
}
