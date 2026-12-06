"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { RotateCcw, ZoomIn, ZoomOut } from "lucide-react";
import { apiUrl, vistaApi } from "@/lib/api";
import {
  canvasToFrame,
  computeZoomedDrawRect,
  frameBoxToCanvas,
  frameToCanvas,
  type ViewportTransform,
} from "@/lib/coordinates";
import type {
  DetectionCandidateOut,
  ObservationOut,
  PromptMarker,
  ToolMode,
} from "@/lib/types";
import { Button } from "@/components/ui/primitives";

interface InteractiveCanvasProps {
  projectId: string;
  frameIdx: number;
  frameWidth: number;
  frameHeight: number;
  toolMode: ToolMode;
  selectedGlobalId: number | null;
  hiddenGlobalIds: Set<number>;
  observations: ObservationOut[];
  promptMarkers: PromptMarker[];
  candidates: DetectionCandidateOut[];
  selectedCandidateIds: Set<number>;
  maskRevision: number;
  isBusy: boolean;
  onPointPrompt: (x: number, y: number, label: 0 | 1) => void;
  onBoxPrompt: (box: [number, number, number, number]) => void;
  onSelectObject: (globalId: number) => void;
  onToggleCandidate: (candidateId: number) => void;
}

export function InteractiveCanvas({
  projectId,
  frameIdx,
  frameWidth,
  frameHeight,
  toolMode,
  selectedGlobalId,
  hiddenGlobalIds,
  observations,
  promptMarkers,
  candidates,
  selectedCandidateIds,
  maskRevision,
  isBusy,
  onPointPrompt,
  onBoxPrompt,
  onSelectObject,
  onToggleCandidate,
}: InteractiveCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const frameCacheRef = useRef<Map<string, HTMLImageElement>>(new Map());
  const maskCacheRef = useRef<Map<string, HTMLImageElement>>(new Map());

  const [canvasSize, setCanvasSize] = useState({ width: 800, height: 500 });
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [renderTick, setRenderTick] = useState(0);
  const [cursorFrameCoords, setCursorFrameCoords] = useState<{
    x: number;
    y: number;
  } | null>(null);

  const [dragBoxStart, setDragBoxStart] = useState<{ x: number; y: number } | null>(
    null,
  );
  const [dragBoxEnd, setDragBoxEnd] = useState<{ x: number; y: number } | null>(
    null,
  );
  const panDragRef = useRef<{
    active: boolean;
    startX: number;
    startY: number;
    origPanX: number;
    origPanY: number;
  }>({ active: false, startX: 0, startY: 0, origPanX: 0, origPanY: 0 });

  const viewport: ViewportTransform = {
    canvasWidth: canvasSize.width,
    canvasHeight: canvasSize.height,
    frameWidth,
    frameHeight,
    zoom,
    panX: pan.x,
    panY: pan.y,
  };

  // Track container dimensions smoothly
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (!rect) return;
      setCanvasSize({
        width: Math.max(200, Math.floor(rect.width)),
        height: Math.max(200, Math.floor(rect.height)),
      });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Load current frame JPEG into a bounded cache
  useEffect(() => {
    const url = vistaApi.frameUrl(projectId, frameIdx);
    const cache = frameCacheRef.current;
    if (cache.has(url)) {
      setRenderTick((t) => t + 1);
      return;
    }
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (cache.size > 90) {
        const oldest = cache.keys().next().value;
        if (oldest) cache.delete(oldest);
      }
      cache.set(url, img);
      setRenderTick((t) => t + 1);
    };
    img.src = url;
  }, [projectId, frameIdx]);

  // Clear mask cache when maskRevision increments (after refinements/propagations)
  useEffect(() => {
    maskCacheRef.current.clear();
  }, [maskRevision]);

  // Load visible mask PNGs
  useEffect(() => {
    observations.forEach((obs) => {
      if (!obs.has_mask || !obs.mask_url || hiddenGlobalIds.has(obs.global_id)) {
        return;
      }
      const url = `${apiUrl(obs.mask_url)}?v=${maskRevision}`;
      if (maskCacheRef.current.has(url)) return;
      const img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = () => {
        if (maskCacheRef.current.size > 120) {
          const oldest = maskCacheRef.current.keys().next().value;
          if (oldest) maskCacheRef.current.delete(oldest);
        }
        maskCacheRef.current.set(url, img);
        setRenderTick((t) => t + 1);
      };
      img.src = url;
    });
  }, [observations, hiddenGlobalIds, maskRevision]);

  // Draw frame, masks, boxes, candidates, prompts, and drag rubber-band
  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const targetW = Math.floor(canvasSize.width * dpr);
    const targetH = Math.floor(canvasSize.height * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.fillStyle = "#080a0d";
    ctx.fillRect(0, 0, canvasSize.width, canvasSize.height);

    const rect = computeZoomedDrawRect(viewport);
    const frameUrl = vistaApi.frameUrl(projectId, frameIdx);
    const frameImg = frameCacheRef.current.get(frameUrl);
    if (frameImg && frameImg.complete) {
      ctx.drawImage(frameImg, rect.x, rect.y, rect.width, rect.height);
    }

    // 1. Segmentation masks
    for (const obs of observations) {
      if (hiddenGlobalIds.has(obs.global_id)) continue;
      if (obs.has_mask && obs.mask_url) {
        const mUrl = `${apiUrl(obs.mask_url)}?v=${maskRevision}`;
        const mImg = maskCacheRef.current.get(mUrl);
        if (mImg && mImg.complete) {
          ctx.drawImage(mImg, rect.x, rect.y, rect.width, rect.height);
        }
      }
    }

    // 2. Tracked / segmented bounding boxes + labels
    for (const obs of observations) {
      if (hiddenGlobalIds.has(obs.global_id) || !obs.bbox) continue;
      const boxCanvas = frameBoxToCanvas(obs.bbox, viewport);
      const isSelected = obs.global_id === selectedGlobalId;
      ctx.save();
      ctx.strokeStyle = obs.color;
      ctx.lineWidth = isSelected ? 2.5 : 1.5;
      ctx.strokeRect(boxCanvas.x, boxCanvas.y, boxCanvas.width, boxCanvas.height);

      const tag = `#${obs.global_id} ${obs.label}${obs.confidence > 0 ? ` ${(obs.confidence * 100).toFixed(0)}%` : ""}`;
      ctx.font = "600 11px -apple-system, BlinkMacSystemFont, Inter, sans-serif";
      const tw = ctx.measureText(tag).width + 10;
      const ty = Math.max(18, boxCanvas.y);
      ctx.fillStyle = obs.color;
      ctx.fillRect(boxCanvas.x, ty - 18, tw, 18);
      ctx.fillStyle = "#06080b";
      ctx.fillText(tag, boxCanvas.x + 5, ty - 5);
      ctx.restore();
    }

    // 3. Grounding DINO text-detection candidates
    for (const cand of candidates) {
      const boxCanvas = frameBoxToCanvas(cand.box, viewport);
      const isPicked = selectedCandidateIds.has(cand.candidate_id);
      ctx.save();
      ctx.setLineDash([6, 4]);
      ctx.strokeStyle = isPicked ? "#38bdf8" : "#facc15";
      ctx.lineWidth = isPicked ? 2.5 : 1.75;
      ctx.strokeRect(boxCanvas.x, boxCanvas.y, boxCanvas.width, boxCanvas.height);
      ctx.setLineDash([]);

      const tag = `C${cand.candidate_id} ${cand.label} ${(cand.confidence * 100).toFixed(0)}%`;
      ctx.font = "600 11px -apple-system, BlinkMacSystemFont, Inter, sans-serif";
      const tw = ctx.measureText(tag).width + 10;
      const ty = Math.max(18, boxCanvas.y);
      ctx.fillStyle = isPicked ? "#38bdf8" : "#facc15";
      ctx.fillRect(boxCanvas.x, ty - 18, tw, 18);
      ctx.fillStyle = "#06080b";
      ctx.fillText(tag, boxCanvas.x + 5, ty - 5);
      ctx.restore();
    }

    // 4. Positive / Negative prompt markers for current frame
    for (const m of promptMarkers) {
      if (m.frame_idx !== frameIdx) continue;
      const pt = frameToCanvas(m.x, m.y, viewport);
      ctx.save();
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 5.5, 0, Math.PI * 2);
      ctx.fillStyle = m.label === 1 ? "#22c55e" : "#ef4444";
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = "#ffffff";
      ctx.stroke();
      ctx.restore();
    }

    // 5. Active box-drawing rubber-band
    if (dragBoxStart && dragBoxEnd) {
      const p1 = frameToCanvas(dragBoxStart.x, dragBoxStart.y, viewport);
      const p2 = frameToCanvas(dragBoxEnd.x, dragBoxEnd.y, viewport);
      const x = Math.min(p1.x, p2.x);
      const y = Math.min(p1.y, p2.y);
      const w = Math.abs(p2.x - p1.x);
      const h = Math.abs(p2.y - p1.y);
      ctx.save();
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 3]);
      ctx.strokeRect(x, y, w, h);
      ctx.fillStyle = "rgba(56, 189, 248, 0.12)";
      ctx.fillRect(x, y, w, h);
      ctx.restore();
    }

    ctx.restore();
  }, [
    canvasSize,
    viewport,
    projectId,
    frameIdx,
    observations,
    hiddenGlobalIds,
    selectedGlobalId,
    candidates,
    selectedCandidateIds,
    promptMarkers,
    dragBoxStart,
    dragBoxEnd,
    maskRevision,
    renderTick,
  ]);

  useEffect(() => {
    draw();
  }, [draw]);

  const getLocalCanvasCoords = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    return {
      cx: e.clientX - rect.left,
      cy: e.clientY - rect.top,
    };
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const { cx, cy } = getLocalCanvasCoords(e);

    // Middle-click, Alt+click, or Pan mode starts panning
    if (toolMode === "pan" || e.button === 1 || e.altKey) {
      panDragRef.current = {
        active: true,
        startX: e.clientX,
        startY: e.clientY,
        origPanX: pan.x,
        origPanY: pan.y,
      };
      return;
    }

    if (isBusy) return;

    const framePt = canvasToFrame(cx, cy, viewport);
    if (!framePt.inBounds) return;

    // Check if user clicked directly on a detection candidate box
    for (const cand of candidates) {
      const [bx1, by1, bx2, by2] = cand.box;
      if (
        framePt.x >= bx1 &&
        framePt.x <= bx2 &&
        framePt.y >= by1 &&
        framePt.y <= by2 &&
        e.shiftKey
      ) {
        onToggleCandidate(cand.candidate_id);
        return;
      }
    }

    if (toolMode === "box") {
      setDragBoxStart({ x: framePt.x, y: framePt.y });
      setDragBoxEnd({ x: framePt.x, y: framePt.y });
      return;
    }

    // Point prompt (+ or -)
    const label: 0 | 1 = e.button === 2 || toolMode === "point_neg" ? 0 : 1;
    onPointPrompt(framePt.x, framePt.y, label);
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (panDragRef.current.active) {
      const dx = e.clientX - panDragRef.current.startX;
      const dy = e.clientY - panDragRef.current.startY;
      setPan({
        x: panDragRef.current.origPanX + dx,
        y: panDragRef.current.origPanY + dy,
      });
      return;
    }

    const { cx, cy } = getLocalCanvasCoords(e);
    const framePt = canvasToFrame(cx, cy, viewport);
    setCursorFrameCoords(framePt.inBounds ? { x: framePt.x, y: framePt.y } : null);

    if (dragBoxStart) {
      setDragBoxEnd({ x: framePt.x, y: framePt.y });
    }
  };

  const handleMouseUp = () => {
    if (panDragRef.current.active) {
      panDragRef.current.active = false;
      return;
    }
    if (dragBoxStart && dragBoxEnd) {
      const x1 = Math.min(dragBoxStart.x, dragBoxEnd.x);
      const y1 = Math.min(dragBoxStart.y, dragBoxEnd.y);
      const x2 = Math.max(dragBoxStart.x, dragBoxEnd.x);
      const y2 = Math.max(dragBoxStart.y, dragBoxEnd.y);
      setDragBoxStart(null);
      setDragBoxEnd(null);
      if (x2 - x1 >= 6 && y2 - y1 >= 6) {
        onBoxPrompt([x1, y1, x2, y2]);
      } else {
        // Small click inside an existing object box selects it
        const hit = observations.find(
          (obs) =>
            obs.bbox &&
            x1 >= obs.bbox[0] &&
            x1 <= obs.bbox[2] &&
            y1 >= obs.bbox[1] &&
            y1 <= obs.bbox[3],
        );
        if (hit) onSelectObject(hit.global_id);
      }
    }
  };

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.12 : 0.89;
    setZoom((z) => Number(Math.max(0.4, Math.min(6, z * factor)).toFixed(2)));
  };

  const cursorClass =
    toolMode === "pan"
      ? "cursor-grab active:cursor-grabbing"
      : "cursor-crosshair";

  return (
    <div
      ref={containerRef}
      className="relative flex-1 overflow-hidden bg-[#080a0d] select-none"
    >
      <canvas
        ref={canvasRef}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={() => {
          panDragRef.current.active = false;
          setCursorFrameCoords(null);
        }}
        onContextMenu={(e) => e.preventDefault()}
        onWheel={handleWheel}
        className={`h-full w-full block ${cursorClass}`}
      />

      {/* Top-right floating zoom & coordinate HUD */}
      <div className="absolute top-3 right-3 flex items-center gap-1.5 rounded-md border border-[#262c38] bg-[#11141a]/90 px-2 py-1 text-[11px] text-slate-300 backdrop-blur">
        {cursorFrameCoords && (
          <span className="font-mono text-slate-400 pr-2 border-r border-[#262c38]">
            {Math.round(cursorFrameCoords.x)}, {Math.round(cursorFrameCoords.y)} px
          </span>
        )}
        <span className="font-mono w-10 text-center">
          {Math.round(zoom * 100)}%
        </span>
        <Button
          size="sm"
          variant="ghost"
          className="h-6 w-6 p-0"
          onClick={() => setZoom((z) => Math.min(6, Number((z * 1.2).toFixed(2))))}
          title="Zoom in"
        >
          <ZoomIn className="h-3.5 w-3.5" />
        </Button>
        <Button
          size="sm"
          variant="ghost"
          className="h-6 w-6 p-0"
          onClick={() => setZoom((z) => Math.max(0.4, Number((z / 1.2).toFixed(2))))}
          title="Zoom out"
        >
          <ZoomOut className="h-3.5 w-3.5" />
        </Button>
        <Button
          size="sm"
          variant="ghost"
          className="h-6 w-6 p-0"
          onClick={() => {
            setZoom(1);
            setPan({ x: 0, y: 0 });
          }}
          title="Reset view"
        >
          <RotateCcw className="h-3.5 w-3.5" />
        </Button>
      </div>
    </div>
  );
}
