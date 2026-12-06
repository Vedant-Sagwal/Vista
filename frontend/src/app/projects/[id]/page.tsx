"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { ArrowLeft, Check, Cpu, Download, Film, Pencil, Upload } from "lucide-react";
import { vistaApi } from "@/lib/api";
import type {
  DetectionCandidateOut,
  JobOut,
  ObjectTrajectoryOut,
  ObservationOut,
  ProjectOut,
  PromptMarker,
  ToolMode,
  TrackedObjectOut,
} from "@/lib/types";
import { Badge, Button } from "@/components/ui/primitives";
import { DetectionBar } from "@/components/workspace/DetectionBar";
import { ExportModal } from "@/components/workspace/ExportModal";
import { InteractiveCanvas } from "@/components/workspace/InteractiveCanvas";
import { ObjectSidebar } from "@/components/workspace/ObjectSidebar";
import { RightInspector } from "@/components/workspace/RightInspector";
import { TimelineBar } from "@/components/workspace/TimelineBar";

export default function ProjectWorkspacePage() {
  const params = useParams<{ id: string }>();
  const projectId = params.id;

  const [project, setProject] = useState<ProjectOut | null>(null);
  const [objects, setObjects] = useState<TrackedObjectOut[]>([]);
  const [frameIdx, setFrameIdx] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [observations, setObservations] = useState<ObservationOut[]>([]);
  const [lanes, setLanes] = useState<Record<string, number[]>>({});
  const [trajectories, setTrajectories] = useState<ObjectTrajectoryOut[]>([]);

  const [toolMode, setToolMode] = useState<ToolMode>("point_pos");
  const [selectedGlobalId, setSelectedGlobalId] = useState<number | null>(null);
  const [hiddenGlobalIds, setHiddenGlobalIds] = useState<Set<number>>(new Set());
  const [newObjectLabel, setNewObjectLabel] = useState("object");
  const [promptMarkers, setPromptMarkers] = useState<PromptMarker[]>([]);
  const [maskRevision, setMaskRevision] = useState(1);

  const [textPrompt, setTextPrompt] = useState("");
  const [candidates, setCandidates] = useState<DetectionCandidateOut[]>([]);
  const [selectedCandidateIds, setSelectedCandidateIds] = useState<Set<number>>(
    new Set(),
  );

  const [activeJob, setActiveJob] = useState<JobOut | null>(null);
  const [busyAction, setBusyAction] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [exportOpen, setExportOpen] = useState(false);
  const [renamingProject, setRenamingProject] = useState(false);
  const [projectNameDraft, setProjectNameDraft] = useState("");
  const [memoryToast, setMemoryToast] = useState<string | null>(null);

  const sseCleanupRef = useRef<(() => void) | null>(null);

  const refreshMetadata = useCallback(async () => {
    try {
      const [proj, objs, timeline, trajs] = await Promise.all([
        vistaApi.getProject(projectId),
        vistaApi.listObjects(projectId),
        vistaApi.getTimeline(projectId),
        vistaApi.getTrajectories(projectId),
      ]);
      setProject(proj);
      setObjects(objs);
      setLanes(timeline.lanes);
      setTrajectories(trajs);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load project.");
    }
  }, [projectId]);

  const refreshFrameAnnotations = useCallback(
    async (idx: number) => {
      try {
        const res = await vistaApi.getFrameAnnotations(projectId, idx);
        setObservations(res.objects);
      } catch {
        setObservations([]);
      }
    },
    [projectId],
  );

  useEffect(() => {
    refreshMetadata();
    return () => {
      sseCleanupRef.current?.();
    };
  }, [refreshMetadata]);

  useEffect(() => {
    if (!project?.has_video) return;
    refreshFrameAnnotations(frameIdx);
  }, [project?.has_video, frameIdx, maskRevision, refreshFrameAnnotations]);

  // Playback timer
  useEffect(() => {
    if (!isPlaying || !project || project.frame_count <= 1) return;
    const fps = project.fps && project.fps > 0 ? project.fps : 24;
    const intervalMs = Math.max(25, Math.round(1000 / Math.min(fps, 30)));
    const timer = window.setInterval(() => {
      setFrameIdx((prev) => {
        const next = prev + 1;
        if (next >= project.frame_count) {
          setIsPlaying(false);
          return prev;
        }
        return next;
      });
    }, intervalMs);
    return () => window.clearInterval(timer);
  }, [isPlaying, project]);

  // Keyboard navigation shortcuts
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA") return;
      if (e.code === "Space") {
        e.preventDefault();
        setIsPlaying((p) => !p);
      } else if (e.code === "ArrowLeft") {
        setIsPlaying(false);
        setFrameIdx((f) => Math.max(0, f - 1));
      } else if (e.code === "ArrowRight") {
        setIsPlaying(false);
        setFrameIdx((f) =>
          Math.min(Math.max(0, (project?.frame_count || 1) - 1), f + 1),
        );
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [project?.frame_count]);

  const attachJobStream = (job: JobOut) => {
    setActiveJob(job);
    sseCleanupRef.current?.();
    sseCleanupRef.current = vistaApi.subscribeJobEvents(
      projectId,
      job.job_id,
      (ev) => {
        setActiveJob(ev);
        if (["completed", "cancelled", "failed"].includes(ev.status)) {
          setMaskRevision((r) => r + 1);
          refreshMetadata();
          refreshFrameAnnotations(frameIdx);
          if (ev.status === "failed" && ev.error) {
            setError(ev.error);
          }
        }
      },
    );
  };

  const handleUploadVideo = async (file: File) => {
    setBusyAction(true);
    setError(null);
    try {
      const updated = await vistaApi.uploadVideo(projectId, file);
      setProject(updated);
      setFrameIdx(0);
      await refreshMetadata();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setBusyAction(false);
    }
  };

  const handlePointPrompt = async (x: number, y: number, label: 0 | 1) => {
    setBusyAction(true);
    setError(null);
    try {
      const res = await vistaApi.addPointsPrompt(projectId, {
        frame_idx: frameIdx,
        global_id: selectedGlobalId,
        label: newObjectLabel.trim() || "object",
        points: [{ x, y, label }],
        clear_old_points: false,
      });
      setSelectedGlobalId(res.global_id);
      setPromptMarkers((prev) => [
        ...prev,
        { frame_idx: frameIdx, global_id: res.global_id, x, y, label },
      ]);
      setMaskRevision((r) => r + 1);
      await Promise.all([refreshMetadata(), refreshFrameAnnotations(frameIdx)]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Point prompt failed.");
    } finally {
      setBusyAction(false);
    }
  };

  const handleBoxPrompt = async (box: [number, number, number, number]) => {
    setBusyAction(true);
    setError(null);
    try {
      const res = await vistaApi.addBoxPrompt(projectId, {
        frame_idx: frameIdx,
        global_id: selectedGlobalId,
        label: newObjectLabel.trim() || "object",
        box,
      });
      setSelectedGlobalId(res.global_id);
      setMaskRevision((r) => r + 1);
      await Promise.all([refreshMetadata(), refreshFrameAnnotations(frameIdx)]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Box prompt failed.");
    } finally {
      setBusyAction(false);
    }
  };

  const handlePropagate = async (direction: "forward" | "backward" | "both") => {
    setError(null);
    try {
      const job = await vistaApi.propagateMasks(projectId, {
        start_frame_idx: frameIdx,
        direction,
      });
      attachJobStream(job);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Propagation failed to start.");
    }
  };

  const handleDeleteObject = async (globalId: number) => {
    setBusyAction(true);
    setError(null);
    try {
      await vistaApi.deleteObject(projectId, globalId);
      if (selectedGlobalId === globalId) setSelectedGlobalId(null);
      setPromptMarkers((prev) => prev.filter((m) => m.global_id !== globalId));
      setMaskRevision((r) => r + 1);
      await Promise.all([refreshMetadata(), refreshFrameAnnotations(frameIdx)]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete object.");
    } finally {
      setBusyAction(false);
    }
  };

  const handleRunTextDetect = async () => {
    if (!textPrompt.trim()) return;
    setBusyAction(true);
    setError(null);
    try {
      const res = await vistaApi.detectTextPrompt(projectId, {
        frame_idx: frameIdx,
        text_prompt: textPrompt,
      });
      setCandidates(res.candidates);
      setSelectedCandidateIds(
        new Set(res.candidates.map((c) => c.candidate_id)),
      );
      if (res.candidates.length === 0) {
        setError(`No candidates found on frame ${frameIdx} for "${res.prompt_used}".`);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Text detection failed.");
    } finally {
      setBusyAction(false);
    }
  };

  const handleSegmentSelectedCandidates = async () => {
    const picked = candidates.filter((c) =>
      selectedCandidateIds.has(c.candidate_id),
    );
    if (picked.length === 0) return;
    setBusyAction(true);
    setError(null);
    try {
      let lastGid: number | null = null;
      for (const cand of picked) {
        const res = await vistaApi.addBoxPrompt(projectId, {
          frame_idx: frameIdx,
          global_id: null, // each candidate becomes a distinct object
          label: cand.label,
          box: cand.box,
        });
        lastGid = res.global_id;
      }
      if (lastGid !== null) setSelectedGlobalId(lastGid);
      setCandidates([]);
      setSelectedCandidateIds(new Set());
      setMaskRevision((r) => r + 1);
      await Promise.all([refreshMetadata(), refreshFrameAnnotations(frameIdx)]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to segment candidates.");
    } finally {
      setBusyAction(false);
    }
  };

  const handleRunAutoTrack = async () => {
    if (!textPrompt.trim()) return;
    setError(null);
    try {
      setCandidates([]);
      const job = await vistaApi.startTracking(projectId, {
        text_prompt: textPrompt,
        mode: "auto_detect_and_track",
        use_sam2_masks: true,
        estimate_depth: true,
      });
      attachJobStream(job);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start tracking.");
    }
  };

  const handleEnrich3D = async () => {
    setError(null);
    try {
      const job = await vistaApi.startTracking(projectId, {
        mode: "enrich_segmented_objects",
        estimate_depth: true,
      });
      attachJobStream(job);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start 3D enrichment.");
    }
  };

  const handleCancelJob = async (jobId: string) => {
    try {
      await vistaApi.cancelJob(projectId, jobId);
    } catch {
      // ignore
    }
  };

  const handleRenameObject = async (globalId: number, label: string) => {
    try {
      await vistaApi.renameObject(projectId, globalId, label);
      await Promise.all([refreshMetadata(), refreshFrameAnnotations(frameIdx)]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to rename object.");
    }
  };

  const handleSaveProjectName = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!projectNameDraft.trim()) {
      setRenamingProject(false);
      return;
    }
    try {
      const updated = await vistaApi.renameProject(projectId, projectNameDraft.trim());
      setProject(updated);
      setRenamingProject(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to rename project.");
    }
  };

  const handleFreeMemory = async () => {
    try {
      await vistaApi.unloadModels();
      setMemoryToast("Idle models unloaded");
      window.setTimeout(() => setMemoryToast(null), 2500);
    } catch {
      // ignore
    }
  };

  const isRunningJob = activeJob?.status === "running";
  const isBusy = busyAction || isRunningJob;

  const selectedObject = useMemo(
    () => objects.find((o) => o.global_id === selectedGlobalId) || null,
    [objects, selectedGlobalId],
  );
  const currentObservation = useMemo(
    () => observations.find((o) => o.global_id === selectedGlobalId) || null,
    [observations, selectedGlobalId],
  );

  return (
    <div className="h-screen flex flex-col bg-[#0b0d10] text-slate-100 overflow-hidden">
      {/* Top Project Header */}
      <header className="h-11 shrink-0 border-b border-[#222834] bg-[#0f1318] px-3 flex items-center justify-between gap-3">
        <div className="flex items-center gap-2.5 min-w-0">
          <Link href="/">
            <Button size="sm" variant="ghost">
              <ArrowLeft className="h-3.5 w-3.5" />
              Projects
            </Button>
          </Link>
          <div className="h-4 w-px bg-[#252c38]" />
          {renamingProject ? (
            <form onSubmit={handleSaveProjectName} className="flex items-center gap-1">
              <input
                value={projectNameDraft}
                onChange={(e) => setProjectNameDraft(e.target.value)}
                autoFocus
                className="h-6 rounded border border-sky-500/60 bg-[#0b0e13] px-2 text-xs text-slate-100 focus:outline-none"
              />
              <Button size="sm" variant="primary" type="submit" className="h-6 px-2">
                <Check className="h-3 w-3" />
              </Button>
            </form>
          ) : (
            <button
              type="button"
              onClick={() => {
                setProjectNameDraft(project?.name || "");
                setRenamingProject(true);
              }}
              className="flex items-center gap-1.5 text-xs font-semibold truncate hover:text-sky-300 cursor-pointer"
              title="Click to rename project"
            >
              <span className="truncate">{project?.name || "Loading..."}</span>
              <Pencil className="h-3 w-3 text-slate-500" />
            </button>
          )}
          {project && <Badge>{project.status}</Badge>}
        </div>

        <div className="flex items-center gap-2 text-[11px] text-slate-400">
          {project?.has_video && (
            <span className="font-mono hidden md:inline">
              {project.width}×{project.height} · {project.fps} fps ·{" "}
              {project.frame_count} frames
            </span>
          )}
          {memoryToast && (
            <Badge className="border-emerald-500/30 bg-emerald-500/10 text-emerald-300">
              {memoryToast}
            </Badge>
          )}
          <Button
            size="sm"
            variant="ghost"
            onClick={handleFreeMemory}
            disabled={isBusy}
            title="Unload idle ML models to free Apple Silicon unified memory"
          >
            <Cpu className="h-3.5 w-3.5" />
            Free RAM
          </Button>
          {project?.has_video && (
            <Button
              size="sm"
              variant="secondary"
              onClick={() => setExportOpen(true)}
            >
              <Download className="h-3.5 w-3.5" />
              Export
            </Button>
          )}
          <label className="cursor-pointer">
            <span className="inline-flex items-center gap-1 rounded border border-[#2a3140] bg-[#171c24] px-2 py-1 text-[11px] text-slate-200 hover:bg-[#1f2632]">
              <Upload className="h-3 w-3" />
              {project?.has_video ? "Replace Video" : "Upload Video"}
            </span>
            <input
              type="file"
              accept=".mp4,.mov,.avi,.mkv,.webm,video/*"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) handleUploadVideo(f);
              }}
            />
          </label>
        </div>
      </header>

      {error && (
        <div className="shrink-0 bg-red-500/15 border-b border-red-500/30 px-4 py-1.5 text-xs text-red-200 flex items-center justify-between">
          <span>{error}</span>
          <button
            type="button"
            onClick={() => setError(null)}
            className="text-red-300 hover:text-white text-[11px] underline cursor-pointer"
          >
            Dismiss
          </button>
        </div>
      )}

      {!project?.has_video ? (
        <div className="flex-1 flex flex-col items-center justify-center gap-3 text-slate-400 p-8">
          <Film className="h-10 w-10 text-slate-600" />
          <p className="text-sm font-medium text-slate-200">
            No video uploaded to this project yet
          </p>
          <p className="text-xs text-slate-500">
            Use &ldquo;Upload Video&rdquo; in the top right to extract frames and begin segmenting.
          </p>
        </div>
      ) : (
        <>
          <DetectionBar
            toolMode={toolMode}
            onChangeTool={setToolMode}
            textPrompt={textPrompt}
            onChangeTextPrompt={setTextPrompt}
            candidates={candidates}
            selectedCandidateIds={selectedCandidateIds}
            isBusy={isBusy}
            onRunTextDetect={handleRunTextDetect}
            onToggleCandidate={(cid) => {
              setSelectedCandidateIds((prev) => {
                const next = new Set(prev);
                if (next.has(cid)) next.delete(cid);
                else next.add(cid);
                return next;
              });
            }}
            onSegmentSelectedCandidates={handleSegmentSelectedCandidates}
            onClearCandidates={() => {
              setCandidates([]);
              setSelectedCandidateIds(new Set());
            }}
            onPropagate={handlePropagate}
            onRunAutoTrack={handleRunAutoTrack}
          />

          <div className="flex-1 flex min-h-0">
            <ObjectSidebar
              objects={objects}
              frameObservations={observations}
              selectedGlobalId={selectedGlobalId}
              hiddenGlobalIds={hiddenGlobalIds}
              newObjectLabel={newObjectLabel}
              onChangeNewObjectLabel={setNewObjectLabel}
              onSelectObject={setSelectedGlobalId}
              onToggleVisibility={(gid) => {
                setHiddenGlobalIds((prev) => {
                  const next = new Set(prev);
                  if (next.has(gid)) next.delete(gid);
                  else next.add(gid);
                  return next;
                });
              }}
              onDeleteObject={handleDeleteObject}
              onRenameObject={handleRenameObject}
            />

            <InteractiveCanvas
              projectId={projectId}
              frameIdx={frameIdx}
              frameWidth={project.width || 640}
              frameHeight={project.height || 360}
              toolMode={toolMode}
              selectedGlobalId={selectedGlobalId}
              hiddenGlobalIds={hiddenGlobalIds}
              observations={observations}
              promptMarkers={promptMarkers}
              candidates={candidates}
              selectedCandidateIds={selectedCandidateIds}
              maskRevision={maskRevision}
              isBusy={isBusy}
              onPointPrompt={handlePointPrompt}
              onBoxPrompt={handleBoxPrompt}
              onSelectObject={setSelectedGlobalId}
              onToggleCandidate={(cid) => {
                setSelectedCandidateIds((prev) => {
                  const next = new Set(prev);
                  if (next.has(cid)) next.delete(cid);
                  else next.add(cid);
                  return next;
                });
              }}
            />

            <RightInspector
              selectedObject={selectedObject}
              currentObservation={currentObservation}
              trajectories={trajectories}
              frameWidth={project.width || 640}
              frameHeight={project.height || 360}
              isBusy={isBusy}
              onEnrich3D={handleEnrich3D}
            />
          </div>

          <TimelineBar
            frameIdx={frameIdx}
            frameCount={project.frame_count}
            fps={project.fps || 25}
            isPlaying={isPlaying}
            objects={objects}
            lanes={lanes}
            activeJob={activeJob}
            onSeek={(f) => {
              setIsPlaying(false);
              setFrameIdx(f);
            }}
            onTogglePlay={() => setIsPlaying((p) => !p)}
            onCancelJob={handleCancelJob}
          />
        </>
      )}

      <ExportModal
        projectId={projectId}
        isOpen={exportOpen}
        onClose={() => setExportOpen(false)}
      />
    </div>
  );
}
