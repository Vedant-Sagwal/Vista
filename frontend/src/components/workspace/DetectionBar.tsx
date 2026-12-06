"use client";

import React from "react";
import {
  ArrowLeftRight,
  ArrowRight,
  Check,
  Crosshair,
  Hand,
  MinusCircle,
  PlusCircle,
  Radar,
  Search,
  SquareDashedMousePointer,
} from "lucide-react";
import { Badge, Button, Input } from "@/components/ui/primitives";
import type { DetectionCandidateOut, ToolMode } from "@/lib/types";

interface DetectionBarProps {
  toolMode: ToolMode;
  onChangeTool: (mode: ToolMode) => void;
  textPrompt: string;
  onChangeTextPrompt: (val: string) => void;
  candidates: DetectionCandidateOut[];
  selectedCandidateIds: Set<number>;
  isBusy: boolean;
  onRunTextDetect: () => void;
  onToggleCandidate: (id: number) => void;
  onSegmentSelectedCandidates: () => void;
  onClearCandidates: () => void;
  onPropagate: (direction: "forward" | "backward" | "both") => void;
  onRunAutoTrack: () => void;
}

export function DetectionBar({
  toolMode,
  onChangeTool,
  textPrompt,
  onChangeTextPrompt,
  candidates,
  selectedCandidateIds,
  isBusy,
  onRunTextDetect,
  onToggleCandidate,
  onSegmentSelectedCandidates,
  onClearCandidates,
  onPropagate,
  onRunAutoTrack,
}: DetectionBarProps) {
  return (
    <div className="border-b border-[#222834] bg-[#11151c] px-3 py-2 space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        {/* Interactive SAM 2 Canvas Tools */}
        <div className="flex items-center gap-1">
          <Button
            size="sm"
            variant={toolMode === "point_pos" ? "primary" : "secondary"}
            onClick={() => onChangeTool("point_pos")}
            title="Positive point click (+)"
          >
            <PlusCircle className="h-3.5 w-3.5" />
            Point +
          </Button>
          <Button
            size="sm"
            variant={toolMode === "point_neg" ? "primary" : "secondary"}
            onClick={() => onChangeTool("point_neg")}
            title="Negative point refinement (-)"
          >
            <MinusCircle className="h-3.5 w-3.5" />
            Point -
          </Button>
          <Button
            size="sm"
            variant={toolMode === "box" ? "primary" : "secondary"}
            onClick={() => onChangeTool("box")}
            title="Draw bounding box prompt"
          >
            <SquareDashedMousePointer className="h-3.5 w-3.5" />
            Box
          </Button>
          <Button
            size="sm"
            variant={toolMode === "pan" ? "primary" : "secondary"}
            onClick={() => onChangeTool("pan")}
            title="Pan / Zoom canvas"
          >
            <Hand className="h-3.5 w-3.5" />
            Pan
          </Button>

          <div className="mx-1 h-5 w-px bg-[#252c38]" />

          <Button
            size="sm"
            variant="secondary"
            disabled={isBusy}
            onClick={() => onPropagate("forward")}
          >
            <ArrowRight className="h-3.5 w-3.5" />
            Propagate
          </Button>
          <Button
            size="sm"
            variant="secondary"
            disabled={isBusy}
            onClick={() => onPropagate("both")}
          >
            <ArrowLeftRight className="h-3.5 w-3.5" />
            Both
          </Button>
        </div>

        {/* Grounding DINO Text Selection + Auto-Track */}
        <div className="flex items-center gap-1.5 flex-1 max-w-xl justify-end">
          <Input
            value={textPrompt}
            onChange={(e) => onChangeTextPrompt(e.target.value)}
            placeholder='Text prompt (e.g. "the sheep on the left. basketball.")'
            className="max-w-xs"
            onKeyDown={(e) => {
              if (e.key === "Enter" && !isBusy && textPrompt.trim()) {
                onRunTextDetect();
              }
            }}
          />
          <Button
            size="sm"
            variant="secondary"
            disabled={isBusy || !textPrompt.trim()}
            onClick={onRunTextDetect}
          >
            <Search className="h-3.5 w-3.5" />
            Find on Frame
          </Button>
          <Button
            size="sm"
            variant="primary"
            disabled={isBusy || !textPrompt.trim()}
            onClick={onRunAutoTrack}
            title="Run Grounding DINO + ByteTrack + DINOv2 MemoryBank + SAM 2 + 3D Depth"
          >
            <Radar className="h-3.5 w-3.5" />
            Auto-Track + 3D
          </Button>
        </div>
      </div>

      {/* Detection Candidate Picker Strip */}
      {candidates.length > 0 && (
        <div className="flex flex-wrap items-center gap-2 rounded border border-[#262e3c] bg-[#0c1016] px-2.5 py-1.5">
          <span className="text-[11px] font-medium text-slate-300 flex items-center gap-1">
            <Crosshair className="h-3.5 w-3.5 text-yellow-400" />
            Candidates ({candidates.length}):
          </span>
          {candidates.map((c) => {
            const picked = selectedCandidateIds.has(c.candidate_id);
            return (
              <button
                key={c.candidate_id}
                type="button"
                onClick={() => onToggleCandidate(c.candidate_id)}
                className={`inline-flex items-center gap-1.5 rounded border px-2 py-0.5 text-[11px] cursor-pointer transition-colors ${
                  picked
                    ? "border-sky-400 bg-sky-500/20 text-sky-100"
                    : "border-[#2a3140] bg-[#161b24] text-slate-300 hover:border-slate-500"
                }`}
              >
                {picked && <Check className="h-3 w-3 text-sky-300" />}
                <span>
                  C{c.candidate_id}: {c.label}
                </span>
                <Badge>{(c.confidence * 100).toFixed(0)}%</Badge>
              </button>
            );
          })}
          <div className="ml-auto flex items-center gap-1.5">
            <Button
              size="sm"
              variant="primary"
              disabled={isBusy || selectedCandidateIds.size === 0}
              onClick={onSegmentSelectedCandidates}
            >
              Segment Selected ({selectedCandidateIds.size})
            </Button>
            <Button size="sm" variant="ghost" onClick={onClearCandidates}>
              Clear
            </Button>
          </div>
        </div>
      )}
    </div>
  );
}
