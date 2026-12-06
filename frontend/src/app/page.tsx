"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import {
  Cpu,
  Film,
  FolderOpen,
  Plus,
  Trash2,
  Upload,
} from "lucide-react";
import { apiUrl, vistaApi } from "@/lib/api";
import type { HealthStatus, ProjectOut } from "@/lib/types";
import { Badge, Button, Input } from "@/components/ui/primitives";

export default function DashboardPage() {
  const router = useRouter();
  const [projects, setProjects] = useState<ProjectOut[]>([]);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [newName, setNewName] = useState("");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [creating, setCreating] = useState(false);

  const loadData = useCallback(async () => {
    try {
      setError(null);
      const [list, h] = await Promise.all([
        vistaApi.listProjects(),
        vistaApi.health().catch(() => null),
      ]);
      setProjects(list);
      setHealth(h);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Cannot connect to VISTA FastAPI backend on port 8000.",
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    const title = newName.trim() || selectedFile?.name.replace(/\.[^.]+$/, "") || "Untitled Video";
    setCreating(true);
    setError(null);
    try {
      const created = await vistaApi.createProject(title);
      if (selectedFile) {
        await vistaApi.uploadVideo(created.id, selectedFile);
      }
      setNewName("");
      setSelectedFile(null);
      router.push(`/projects/${created.id}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create project.");
    } finally {
      setCreating(false);
    }
  };

  const handleDelete = async (id: string) => {
    try {
      await vistaApi.deleteProject(id);
      setProjects((prev) => prev.filter((p) => p.id !== id));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete project.");
    }
  };

  return (
    <div className="min-h-screen bg-[#0b0d10] text-slate-100">
      <header className="border-b border-[#202632] bg-[#0f1318]">
        <div className="mx-auto max-w-6xl px-6 py-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="h-8 w-8 rounded-md bg-sky-500/15 border border-sky-500/30 flex items-center justify-center">
              <Film className="h-4 w-4 text-sky-400" />
            </div>
            <div>
              <h1 className="text-sm font-semibold tracking-tight">VISTA</h1>
              <p className="text-[11px] text-slate-400">
                Video Intelligence, Segmentation &amp; Tracking Application
              </p>
            </div>
          </div>

          {health ? (
            <div className="flex items-center gap-2 text-xs">
              <Badge className="border-emerald-500/30 bg-emerald-500/10 text-emerald-300">
                <Cpu className="h-3 w-3 mr-1" />
                {health.device.selected_device.toUpperCase()}
                {health.device.mps_verified ? " Verified" : ""}
              </Badge>
              <span className="font-mono text-[11px] text-slate-400">
                RSS {health.device.process_peak_rss_mb.toFixed(0)} MB
              </span>
            </div>
          ) : (
            <Badge className="border-amber-500/30 bg-amber-500/10 text-amber-300">
              Backend Offline
            </Badge>
          )}
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-6 py-8 space-y-8">
        {/* New Project & Upload Card */}
        <section className="rounded-lg border border-[#222834] bg-[#11151c] p-5">
          <h2 className="text-sm font-semibold text-slate-100 mb-1">
            Create New Video Workspace
          </h2>
          <p className="text-xs text-slate-400 mb-4">
            Upload a local MP4, MOV, or MKV clip to extract frames and launch SAM 2 +
            Grounding DINO + Memory-Augmented 3D Tracking.
          </p>
          <form onSubmit={handleCreate} className="grid grid-cols-1 md:grid-cols-12 gap-3 items-center">
            <div className="md:col-span-5">
              <Input
                value={newName}
                onChange={(e) => setNewName(e.target.value)}
                placeholder="Project name (e.g. Basketball Passing)"
              />
            </div>
            <div className="md:col-span-5">
              <label className="flex h-8 w-full cursor-pointer items-center gap-2 rounded-md border border-[#2a3140] bg-[#0e1116] px-2.5 text-xs text-slate-300 hover:border-slate-500">
                <Upload className="h-3.5 w-3.5 text-slate-400 shrink-0" />
                <span className="truncate">
                  {selectedFile ? selectedFile.name : "Choose video file (.mp4, .mov, ...)"}
                </span>
                <input
                  type="file"
                  accept=".mp4,.mov,.avi,.mkv,.webm,video/*"
                  className="hidden"
                  onChange={(e) => setSelectedFile(e.target.files?.[0] || null)}
                />
              </label>
            </div>
            <div className="md:col-span-2 flex justify-end">
              <Button
                type="submit"
                variant="primary"
                disabled={creating}
                className="w-full"
              >
                <Plus className="h-3.5 w-3.5" />
                {creating ? "Creating..." : "Create"}
              </Button>
            </div>
          </form>
        </section>

        {error && (
          <div className="rounded-md border border-red-500/30 bg-red-500/10 px-4 py-3 text-xs text-red-300">
            {error}
          </div>
        )}

        {/* Recent Projects */}
        <section className="space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Recent Projects ({projects.length})
            </h2>
          </div>

          {loading ? (
            <div className="text-xs text-slate-500 py-10 text-center">
              Loading projects...
            </div>
          ) : projects.length === 0 ? (
            <div className="rounded-lg border border-dashed border-[#262d3b] py-14 text-center text-xs text-slate-500">
              No projects yet. Create one above and upload a video to begin.
            </div>
          ) : (
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
              {projects.map((p) => (
                <div
                  key={p.id}
                  className="rounded-lg border border-[#222834] bg-[#11151c] overflow-hidden flex flex-col"
                >
                  <Link
                    href={`/projects/${p.id}`}
                    className="block aspect-video bg-[#080a0d] relative overflow-hidden"
                  >
                    {p.thumbnail_url ? (
                      // eslint-disable-next-line @next/next/no-img-element
                      <img
                        src={apiUrl(p.thumbnail_url)}
                        alt={p.name}
                        className="h-full w-full object-cover"
                      />
                    ) : (
                      <div className="h-full w-full flex items-center justify-center text-slate-600">
                        <Film className="h-8 w-8" />
                      </div>
                    )}
                    <div className="absolute top-2 right-2">
                      <Badge>{p.status}</Badge>
                    </div>
                  </Link>

                  <div className="p-3 flex-1 flex flex-col justify-between gap-3">
                    <div>
                      <Link
                        href={`/projects/${p.id}`}
                        className="text-sm font-medium text-slate-100 hover:text-sky-400 line-clamp-1"
                      >
                        {p.name}
                      </Link>
                      <div className="mt-1 font-mono text-[11px] text-slate-400">
                        {p.has_video
                          ? `${p.width}×${p.height} · ${p.fps} fps · ${p.frame_count} frames`
                          : "No video uploaded"}
                      </div>
                    </div>

                    <div className="flex items-center justify-between pt-2 border-t border-[#1d222c]">
                      <Link href={`/projects/${p.id}`}>
                        <Button size="sm" variant="secondary">
                          <FolderOpen className="h-3.5 w-3.5" />
                          Open
                        </Button>
                      </Link>
                      <Button
                        size="sm"
                        variant="ghost"
                        onClick={() => handleDelete(p.id)}
                        className="text-slate-400 hover:text-red-400"
                        title="Delete project"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </Button>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>
      </main>
    </div>
  );
}
