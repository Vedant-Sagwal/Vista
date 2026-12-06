import type {
  ExportOptions,
  ExportRecordOut,
  FrameAnnotationsOut,
  HealthStatus,
  JobOut,
  ObjectTrajectoryOut,
  ProjectOut,
  TextDetectionResponse,
  TrackedObjectOut,
} from "./types";

export const API_BASE =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://127.0.0.1:8000";

export function apiUrl(path: string): string {
  if (path.startsWith("http://") || path.startsWith("https://")) return path;
  return `${API_BASE}${path.startsWith("/") ? "" : "/"}${path}`;
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(apiUrl(path), {
    ...init,
    headers: {
      ...(init?.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
      ...(init?.headers || {}),
    },
  });
  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data?.detail) message = String(data.detail);
    } catch {
      // ignore non-json body
    }
    throw new Error(message);
  }
  return res.json() as Promise<T>;
}

export const vistaApi = {
  health: () => requestJson<HealthStatus>("/api/health"),

  listProjects: () => requestJson<ProjectOut[]>("/api/projects"),
  createProject: (name: string) =>
    requestJson<ProjectOut>("/api/projects", {
      method: "POST",
      body: JSON.stringify({ name }),
    }),
  getProject: (id: string) => requestJson<ProjectOut>(`/api/projects/${id}`),
  renameProject: (id: string, name: string) =>
    requestJson<ProjectOut>(`/api/projects/${id}`, {
      method: "PATCH",
      body: JSON.stringify({ name }),
    }),
  deleteProject: (id: string) =>
    requestJson<{ deleted: boolean }>(`/api/projects/${id}`, { method: "DELETE" }),

  uploadVideo: (projectId: string, file: File) => {
    const form = new FormData();
    form.append("file", file);
    return requestJson<ProjectOut>(`/api/projects/${projectId}/upload`, {
      method: "POST",
      body: form,
    });
  },

  frameUrl: (projectId: string, frameIdx: number) =>
    apiUrl(`/api/projects/${projectId}/frames/${frameIdx}`),

  getFrameAnnotations: (projectId: string, frameIdx: number) =>
    requestJson<FrameAnnotationsOut>(
      `/api/projects/${projectId}/frames/${frameIdx}/annotations`,
    ),

  initSegmentationSession: (projectId: string) =>
    requestJson<{ project_id: string; initialized: boolean; device: string }>(
      `/api/projects/${projectId}/segmentation/session`,
      { method: "POST" },
    ),

  addPointsPrompt: (
    projectId: string,
    payload: {
      frame_idx: number;
      global_id: number | null;
      label: string;
      points: Array<{ x: number; y: number; label: 0 | 1 }>;
      clear_old_points?: boolean;
    },
  ) =>
    requestJson<{ project_id: string; frame_idx: number; global_id: number }>(
      `/api/projects/${projectId}/segmentation/points`,
      { method: "POST", body: JSON.stringify(payload) },
    ),

  addBoxPrompt: (
    projectId: string,
    payload: {
      frame_idx: number;
      global_id: number | null;
      label: string;
      box: [number, number, number, number];
    },
  ) =>
    requestJson<{ project_id: string; frame_idx: number; global_id: number }>(
      `/api/projects/${projectId}/segmentation/box`,
      { method: "POST", body: JSON.stringify(payload) },
    ),

  propagateMasks: (
    projectId: string,
    payload: {
      start_frame_idx: number;
      direction: "forward" | "backward" | "both";
      max_frames?: number;
    },
  ) =>
    requestJson<JobOut>(`/api/projects/${projectId}/segmentation/propagate`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  deleteObject: (projectId: string, globalId: number) =>
    requestJson<{ deleted: boolean; global_id: number }>(
      `/api/projects/${projectId}/segmentation/objects/${globalId}`,
      { method: "DELETE" },
    ),

  detectTextPrompt: (
    projectId: string,
    payload: {
      frame_idx: number;
      text_prompt: string;
      box_threshold?: number;
      text_threshold?: number;
    },
  ) =>
    requestJson<TextDetectionResponse>(
      `/api/projects/${projectId}/detection/text-prompt`,
      { method: "POST", body: JSON.stringify(payload) },
    ),

  startTracking: (
    projectId: string,
    payload: {
      text_prompt?: string;
      mode: "auto_detect_and_track" | "enrich_segmented_objects";
      box_threshold?: number;
      text_threshold?: number;
      use_sam2_masks?: boolean;
      estimate_depth?: boolean;
      frame_stride?: number;
    },
  ) =>
    requestJson<JobOut>(`/api/projects/${projectId}/tracking/start`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  listObjects: (projectId: string) =>
    requestJson<TrackedObjectOut[]>(`/api/projects/${projectId}/tracking/objects`),

  getTimeline: (projectId: string) =>
    requestJson<{ project_id: string; lanes: Record<string, number[]> }>(
      `/api/projects/${projectId}/tracking/timeline`,
    ),

  getTrajectories: (projectId: string) =>
    requestJson<ObjectTrajectoryOut[]>(
      `/api/projects/${projectId}/tracking/trajectories`,
    ),

  cancelJob: (projectId: string, jobId: string) =>
    requestJson<JobOut>(`/api/projects/${projectId}/jobs/${jobId}/cancel`, {
      method: "POST",
    }),

  renameObject: (projectId: string, globalId: number, label: string) =>
    requestJson<TrackedObjectOut>(
      `/api/projects/${projectId}/segmentation/objects/${globalId}`,
      { method: "PATCH", body: JSON.stringify({ label }) },
    ),

  createExport: (projectId: string, options: ExportOptions) =>
    requestJson<ExportRecordOut>(`/api/projects/${projectId}/export`, {
      method: "POST",
      body: JSON.stringify(options),
    }),

  listExports: (projectId: string) =>
    requestJson<ExportRecordOut[]>(`/api/projects/${projectId}/exports`),

  unloadModels: () =>
    requestJson<{ status: string }>("/api/system/unload", { method: "POST" }),

  subscribeJobEvents: (
    projectId: string,
    jobId: string,
    onEvent: (job: JobOut) => void,
    onError?: () => void,
  ): (() => void) => {
    const es = new EventSource(
      apiUrl(`/api/projects/${projectId}/jobs/${jobId}/events`),
    );
    es.onmessage = (msg) => {
      try {
        const parsed = JSON.parse(msg.data) as JobOut;
        onEvent(parsed);
        if (["completed", "cancelled", "failed"].includes(parsed.status)) {
          es.close();
        }
      } catch {
        // ignore parse error
      }
    };
    es.onerror = () => {
      es.close();
      onError?.();
    };
    return () => es.close();
  },
};
