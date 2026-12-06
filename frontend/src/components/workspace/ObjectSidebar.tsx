"use client";

import React, { useState } from "react";
import { Check, Eye, EyeOff, Pencil, Plus, Trash2 } from "lucide-react";
import { Badge, Button, Input } from "@/components/ui/primitives";
import type { ObservationOut, TrackedObjectOut } from "@/lib/types";

interface ObjectSidebarProps {
  objects: TrackedObjectOut[];
  frameObservations: ObservationOut[];
  selectedGlobalId: number | null;
  hiddenGlobalIds: Set<number>;
  newObjectLabel: string;
  onChangeNewObjectLabel: (label: string) => void;
  onSelectObject: (globalId: number | null) => void;
  onToggleVisibility: (globalId: number) => void;
  onDeleteObject: (globalId: number) => void;
  onRenameObject: (globalId: number, label: string) => void;
}

export function ObjectSidebar({
  objects,
  frameObservations,
  selectedGlobalId,
  hiddenGlobalIds,
  newObjectLabel,
  onChangeNewObjectLabel,
  onSelectObject,
  onToggleVisibility,
  onDeleteObject,
  onRenameObject,
}: ObjectSidebarProps) {
  const [editingId, setEditingId] = useState<number | null>(null);
  const [draftLabel, setDraftLabel] = useState("");
  const obsMap = new Map<number, ObservationOut>();
  frameObservations.forEach((o) => obsMap.set(o.global_id, o));

  return (
    <aside className="w-64 shrink-0 border-r border-[#222834] bg-[#101319] flex flex-col">
      <div className="px-3 py-2.5 border-b border-[#222834] flex items-center justify-between">
        <span className="text-xs font-semibold uppercase tracking-wider text-slate-300">
          Objects ({objects.length})
        </span>
        <Button
          size="sm"
          variant={selectedGlobalId === null ? "primary" : "secondary"}
          onClick={() => onSelectObject(null)}
          title="Next click or box creates a brand-new object"
        >
          <Plus className="h-3.5 w-3.5" />
          New
        </Button>
      </div>

      {/* Label for next newly created object */}
      <div className="px-3 py-2 border-b border-[#1c212b] space-y-1">
        <label className="text-[10px] uppercase tracking-wide text-slate-400">
          {selectedGlobalId === null
            ? "New object label (next click/box)"
            : `Refining Object #${selectedGlobalId}`}
        </label>
        <Input
          value={newObjectLabel}
          onChange={(e) => onChangeNewObjectLabel(e.target.value)}
          placeholder="e.g. basketball, sheep, person"
          disabled={selectedGlobalId !== null}
        />
      </div>

      <div className="flex-1 overflow-y-auto p-2 space-y-1.5">
        {objects.length === 0 ? (
          <div className="rounded-md border border-dashed border-[#252c38] p-4 text-center text-xs text-slate-500">
            Click an object on the video, draw a box, or run Grounding DINO text
            selection to add objects.
          </div>
        ) : (
          objects.map((obj) => {
            const isSelected = obj.global_id === selectedGlobalId;
            const isHidden = hiddenGlobalIds.has(obj.global_id);
            const curObs = obsMap.get(obj.global_id);

            return (
              <div
                key={obj.global_id}
                onClick={() => onSelectObject(obj.global_id)}
                className={`group rounded-md border px-2.5 py-2 cursor-pointer transition-colors ${
                  isSelected
                    ? "border-sky-500/70 bg-sky-500/10"
                    : "border-[#212733] bg-[#141820] hover:border-[#2f3848]"
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 min-w-0 flex-1">
                    <span
                      className="h-2.5 w-2.5 rounded-full shrink-0"
                      style={{ backgroundColor: obj.color }}
                    />
                    {editingId === obj.global_id ? (
                      <form
                        className="flex items-center gap-1 flex-1 min-w-0"
                        onClick={(e) => e.stopPropagation()}
                        onSubmit={(e) => {
                          e.preventDefault();
                          if (draftLabel.trim()) {
                            onRenameObject(obj.global_id, draftLabel.trim());
                          }
                          setEditingId(null);
                        }}
                      >
                        <input
                          value={draftLabel}
                          onChange={(e) => setDraftLabel(e.target.value)}
                          autoFocus
                          className="h-5 w-full rounded border border-sky-500/60 bg-[#0b0e13] px-1.5 text-[11px] text-slate-100 focus:outline-none"
                        />
                        <button
                          type="submit"
                          className="p-0.5 text-sky-400 hover:text-sky-300"
                          title="Save label"
                        >
                          <Check className="h-3 w-3" />
                        </button>
                      </form>
                    ) : (
                      <span className="text-xs font-medium text-slate-100 truncate">
                        #{obj.global_id} {obj.label}
                      </span>
                    )}
                  </div>
                  <div className="flex items-center gap-0.5 shrink-0">
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        setEditingId(obj.global_id);
                        setDraftLabel(obj.label);
                      }}
                      className="p-1 text-slate-500 hover:text-slate-100"
                      title="Rename label"
                    >
                      <Pencil className="h-3 w-3" />
                    </button>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onToggleVisibility(obj.global_id);
                      }}
                      className="p-1 text-slate-400 hover:text-slate-100"
                      title={isHidden ? "Show overlay" : "Hide overlay"}
                    >
                      {isHidden ? (
                        <EyeOff className="h-3.5 w-3.5" />
                      ) : (
                        <Eye className="h-3.5 w-3.5" />
                      )}
                    </button>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onDeleteObject(obj.global_id);
                      }}
                      className="p-1 text-slate-500 hover:text-red-400"
                      title="Delete object"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>

                <div className="mt-1.5 flex items-center gap-1.5 flex-wrap">
                  <Badge>{obj.state}</Badge>
                  {curObs?.has_mask && (
                    <Badge className="text-emerald-300 border-emerald-500/30 bg-emerald-500/10">
                      Mask
                    </Badge>
                  )}
                  {obj.bytetrack_id !== null && (
                    <Badge className="text-sky-300 border-sky-500/30 bg-sky-500/10">
                      BT:{obj.bytetrack_id}
                    </Badge>
                  )}
                </div>
              </div>
            );
          })
        )}
      </div>
    </aside>
  );
}
