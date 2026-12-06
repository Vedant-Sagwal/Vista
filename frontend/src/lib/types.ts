export type ToolMode = "point_pos" | "point_neg" | "box" | "pan";

export interface ProjectOut {
  id: string;
  name: string;
  video_filename: string | null;
  has_video: boolean;
  thumbnail_url: string | null;
  width: number | null;
  height: number | null;
  fps: number | null;
  frame_count: number;
  duration_sec: number | null;
  status: string;
  created_at: string;
  updated_at: string;
}

export interface TrackedObjectOut {
  project_id: string;
  global_id: number;
  label: string;
  color: string;
  sam2_obj_id: number | null;
  bytetrack_id: number | null;
  state: string;
  first_seen_frame: number | null;
  last_seen_frame: number | null;
  mean_confidence: number;
  appearance_samples: number;
}

export interface ObservationOut {
  frame_idx: number;
  global_id: number;
  label: string;
  color: string;
  bbox: [number, number, number, number] | null;
  confidence: number;
  mask_area: number;
  has_mask: boolean;
  mask_url: string | null;
  rel_x: number | null;
  rel_y: number | null;
  rel_z: number | null;
  is_calibrated_metric: boolean;
  state: string;
}

export interface FrameAnnotationsOut {
  project_id: string;
  frame_idx: number;
  objects: ObservationOut[];
}

export interface DetectionCandidateOut {
  candidate_id: number;
  label: string;
  confidence: number;
  box: [number, number, number, number];
}

export interface TextDetectionResponse {
  project_id: string;
  frame_idx: number;
  prompt_used: string;
  device_used: string;
  inference_sec: number;
  candidates: DetectionCandidateOut[];
}

export interface TrajectoryPointOut {
  frame_idx: number;
  bbox: [number, number, number, number] | null;
  center_x: number | null;
  center_y: number | null;
  rel_x: number | null;
  rel_y: number | null;
  rel_z: number | null;
  confidence: number;
  mask_area: number;
  state: string;
}

export interface ObjectTrajectoryOut {
  global_id: number;
  label: string;
  color: string;
  is_calibrated_metric: boolean;
  points: TrajectoryPointOut[];
}

export interface JobOut {
  job_id: string;
  project_id: string;
  job_type: string;
  status: "running" | "completed" | "cancelled" | "failed" | string;
  operation: string;
  current_frame: number;
  total_frames: number;
  progress_pct: number;
  fps: number;
  error: string | null;
  created_at: string;
  updated_at: string;
}

export interface PromptMarker {
  frame_idx: number;
  global_id: number | null;
  x: number;
  y: number;
  label: 0 | 1;
}

export interface HealthStatus {
  status: string;
  device: {
    selected_device: string;
    mps_verified: boolean;
    process_peak_rss_mb: number;
    mps_current_allocated_mb: number | null;
  };
  models: Record<string, boolean>;
}

export interface ExportOptions {
  include_masks: boolean;
  include_boxes: boolean;
  include_ids: boolean;
  include_labels: boolean;
  include_trajectories: boolean;
  include_depth: boolean;
}

export interface ExportArtifactOut {
  name: string;
  filename: string;
  content_type: string;
  size_bytes: number;
  download_url: string;
}

export interface ExportRecordOut {
  export_id: string;
  project_id: string;
  created_at: string;
  options: ExportOptions;
  artifacts: ExportArtifactOut[];
}
