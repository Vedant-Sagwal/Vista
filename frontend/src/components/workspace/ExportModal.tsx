"use client";

import React, { useEffect, useState } from "react";
import { Download, FileArchive, X } from "lucide-react";
import { apiUrl, vistaApi } from "@/lib/api";
import type { ExportOptions, ExportRecordOut } from "@/lib/types";
import { Badge, Button } from "@/components/ui/primitives";

interface ExportModalProps {
  projectId: string;
  isOpen: boolean;
  onClose: () => void;
}

const DEFAULT_OPTIONS: ExportOptions = {
  include_masks: true,
  include_boxes: true,
  include_ids: true,
  include_labels: true,
  include_trajectories: true,
  include_depth: true,
};

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function ExportModal({ projectId, isOpen, onClose }: ExportModalProps) {
  const [options, setOptions] = useState<ExportOptions>(DEFAULT_OPTIONS);
  const [exportsList, setExportsList] = useState<ExportRecordOut[]>([]);
  const [exporting, setExporting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!isOpen) return;
    vistaApi
      .listExports(projectId)
      .then(setExportsList)
      .catch(() => {});
  }, [isOpen, projectId]);

  if (!isOpen) return null;

  const toggle = (key: keyof ExportOptions) => {
    setOptions((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const handleGenerate = async () => {
    setExporting(true);
    setError(null);
    try {
      const rec = await vistaApi.createExport(projectId, options);
      setExportsList((prev) => [rec, ...prev]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Export failed.");
    } finally {
      setExporting(false);
    }
  };

  const optionItems: Array<{ key: keyof ExportOptions; label: string }> = [
    { key: "include_masks", label: "Object Masks" },
    { key: "include_boxes", label: "Bounding Boxes" },
    { key: "include_ids", label: "Global IDs" },
    { key: "include_labels", label: "Class Labels" },
    { key: "include_trajectories", label: "2D Trajectories" },
    { key: "include_depth", label: "Relative Depth (Z~)" },
  ];

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-xs">
      <div className="w-full max-w-2xl rounded-lg border border-[#2a3140] bg-[#11151c] shadow-xl flex flex-col max-h-[85vh]">
        <div className="flex items-center justify-between border-b border-[#222834] px-4 py-3">
          <div className="flex items-center gap-2">
            <FileArchive className="h-4 w-4 text-sky-400" />
            <h2 className="text-sm font-semibold text-slate-100">
              Export Annotated Video &amp; Tracking Data
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="text-slate-400 hover:text-white cursor-pointer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="p-4 space-y-4 overflow-y-auto">
          {/* Annotated Video Options */}
          <div className="rounded-md border border-[#222834] bg-[#141820] p-3 space-y-2.5">
            <div className="text-xs font-medium text-slate-200">
              Annotated Video Overlay Options
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
              {optionItems.map((item) => (
                <label
                  key={item.key}
                  className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer"
                >
                  <input
                    type="checkbox"
                    checked={options[item.key]}
                    onChange={() => toggle(item.key)}
                    className="accent-sky-400 rounded cursor-pointer"
                  />
                  <span>{item.label}</span>
                </label>
              ))}
            </div>
            <div className="pt-1 flex items-center justify-between">
              <span className="text-[11px] text-slate-400">
                Includes MP4 video, mask ZIP, trajectory CSV, 3D JSON, &amp; metadata JSON.
              </span>
              <Button
                variant="primary"
                disabled={exporting}
                onClick={handleGenerate}
              >
                <Download className="h-3.5 w-3.5" />
                {exporting ? "Generating..." : "Generate Export"}
              </Button>
            </div>
          </div>

          {error && (
            <div className="rounded border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-300">
              {error}
            </div>
          )}

          {/* Export Bundles */}
          <div className="space-y-2">
            <div className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Available Exports ({exportsList.length})
            </div>
            {exportsList.length === 0 ? (
              <div className="rounded border border-dashed border-[#262d3b] p-6 text-center text-xs text-slate-500">
                No exports generated yet for this project.
              </div>
            ) : (
              exportsList.map((rec) => (
                <div
                  key={rec.export_id}
                  className="rounded-md border border-[#222834] bg-[#141820] p-3 space-y-2"
                >
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-mono text-slate-200">{rec.export_id}</span>
                    <Badge>{rec.artifacts.length} files</Badge>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5">
                    {rec.artifacts.map((art) => (
                      <a
                        key={art.filename}
                        href={apiUrl(art.download_url)}
                        download={art.filename}
                        className="flex items-center justify-between rounded border border-[#252c38] bg-[#0e1116] px-2.5 py-1.5 text-xs text-slate-200 hover:border-sky-500/60"
                      >
                        <span className="truncate pr-2">{art.name}</span>
                        <span className="font-mono text-[10px] text-slate-400 shrink-0">
                          {formatBytes(art.size_bytes)}
                        </span>
                      </a>
                    ))}
                  </div>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
