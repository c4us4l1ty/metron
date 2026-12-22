export type Json = string | number | boolean | null | Json[] | { [key: string]: Json };

export interface ErrorEnvelope {
  error: {
    code: string;
    message: string;
    details?: unknown;
  };
}

export interface HealthResponse {
  status: string;
  version: string;
  schema_version: number;
  kernel_binary: string | null;
  kernel_backend: string;
  data_directory: string;
}

export interface ReadyResponse {
  status: string;
  checks: Record<string, unknown>;
}

export interface JobRecord {
  schema_version: number;
  id: string;
  kind: "analysis" | "pipeline" | string;
  status: "queued" | "running" | "succeeded" | "failed" | string;
  created_at: number;
  updated_at: number;
  request: Record<string, unknown>;
  progress: Record<string, unknown>;
  result: Record<string, unknown> | null;
  error: { code?: string; message?: string } | null;
  warnings: string[];
  result_url?: string;
  artifact_urls?: Record<string, string>;
}

export interface Measurement {
  id: string;
  quantity: string;
  value: number[] | null;
  uncertainty: number[] | null;
  unit: string;
  status: string;
  event_status?: string;
  method?: string;
  uncertainty_status?: Record<string, unknown>;
  limitations?: string[];
  evidence_ids?: string[];
  [key: string]: unknown;
}

export interface EventHypothesis {
  id: string;
  event_type: string;
  start_time_s: number;
  end_time_s: number;
  event_status: string;
  confidence: number | null;
  evidence_observation_ids?: string[];
  [key: string]: unknown;
}

export interface WorldEnvelope {
  schema_version: number;
  analysis_id: string;
  world_model: {
    observations?: Array<Record<string, unknown>>;
    entities?: Array<Record<string, unknown>>;
    calibrations?: Array<Record<string, unknown>>;
    measurements?: Measurement[];
    relationships?: Array<Record<string, unknown>>;
    event_hypotheses?: EventHypothesis[];
  };
  channel_alignment?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface DomainSpec {
  domain: string;
  operations: Array<{
    operation: string;
    description: string;
    input_columns: string;
    dispatchable: boolean;
    api?: string[];
  }>;
}

export interface DomainResult {
  schema_version: number;
  result_kind: string;
  domain: string;
  operation: string;
  analysis_id: string;
  input_summary: Record<string, unknown>;
  observations: Array<{ id: string; index: number; x: number; y: number; [key: string]: unknown }>;
  measurements: Measurement[];
  models: Array<Record<string, unknown>>;
  events: Array<Record<string, unknown>>;
  warnings: string[];
  limitations: string[];
  provenance: Record<string, unknown>;
  graphs?: LabGraph[];
  [key: string]: unknown;
}

export interface WorldSummary {
  analysis_id: string;
  created_at: number;
  updated_at: number;
  current_revision: number;
  source?: string | null;
  metadata?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface VideoRecord {
  video_id: string;
  original_filename: string;
  stored_filename: string;
  uploaded_at: number;
  size_bytes: number;
  width?: number;
  height?: number;
  fps?: number;
  duration_s?: number;
  [key: string]: unknown;
}

export interface AudioRecord {
  audio_id: string;
  original_filename: string;
  uploaded_at: number;
  sample_rate: number;
  channels: number;
  duration_s: number;
  size_bytes?: number;
  [key: string]: unknown;
}

export interface EntityRecord {
  canonical_id: string;
  entity_type: string;
  label?: string | null;
  aliases?: string[];
  metadata?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface AnalysisResponse {
  analysis_id: string;
  schema_version: number;
  warnings: string[];
  summary: Record<string, unknown>;
  result: WorldEnvelope;
  progress: Record<string, unknown>;
}

export type LabMode = "motion" | "growth" | "color" | "particles" | "photometry";

export interface LabSeries {
  id: string;
  label: string;
  unit: string;
  points: Array<[number, number]>;
}

export interface LabChart {
  id: string;
  label: string;
  x_label: string;
  y_label: string;
  series_ids: string[];
  markers?: number[];
}

/** Metric (SI) stamp attached by the backend when a scale exists. */
export interface LabSiStamp {
  value: number;
  unit: string;
  sigma?: number | null;
  [key: string]: unknown;
}

export interface LabMeasurement {
  id: string;
  label: string;
  value: number | null;
  unit: string;
  uncertainty: number | null;
  note: string | null;
  status: string;
  method: string;
  limitations: string[];
  si?: LabSiStamp | null;
}

/** Result-level SI block: the scale used + limitations for every conversion. */
export interface SiEstimation {
  schema_version?: number;
  algorithm_version?: string;
  m_per_px: number;
  sigma_m_per_px?: number | null;
  source?: string | null;
  calibrated?: boolean;
  basis?: string | null;
  status?: string;
  limitations?: string[];
  warnings?: string[];
  reference_object?: {
    key: string;
    size_m?: number | null;
    sigma_m?: number | null;
  } | null;
  [key: string]: unknown;
}

/** One entry of the standard-object size catalogue (Scale & mass picker). */
export interface StandardObject {
  key: string;
  mean_m: number;
  sigma_m: number;
  aliases: string[];
}

export interface LabContextEstimate {
  id: string;
  category: string;
  label: string;
  value: number | string | null;
  unit: string | null;
  range: number[] | null;
  confidence: number;
  confidence_label: string;
  status: string;
  identifiable: boolean;
  basis: string;
  assumptions: string[];
  limitations: string[];
  method: string;
}

export interface LabContextCandidate {
  mode: LabMode;
  domain: string;
  content_type: string;
  confidence: number;
  basis: string;
}

/** Provenance of WHAT the tracker will follow: local heuristics always run;
 *  an OpenRouter vision model may re-pick among numbered candidates. */
export interface LabTargetSelection {
  algorithm_version?: string;
  suggested_bbox?: number[] | null;
  suggested_start_time_s?: number;
  source?: string;
  confidence?: number;
  object_guess?: string | null;
  warnings?: string[];
}

export interface LabContext {
  schema_version: number;
  provider: string;
  content_type: string;
  recommended_domain: string;
  suggested_mode: LabMode;
  suggested_operation?: string | null;
  classification_source?: string;
  confidence: number;
  confidence_label: string;
  requires_confirmation?: boolean;
  target_selection?: LabTargetSelection | null;
  candidates?: LabContextCandidate[];
  summary: string;
  rationale: string[];
  suggested_start_time_s: number;
  suggested_bbox: number[] | null;
  analysis_time_s: number;
  selection_features: Record<string, unknown>;
  features_summary: Record<string, unknown>;
  estimates: LabContextEstimate[];
  graph_profile?: string;
  suggested_graphs?: string[];
  graph_selection_source?: string;
  graph_rationale?: string;
  warnings: string[];
  limitations: string[];
}

export interface LabGraphSeries {
  id: string;
  label: string;
  unit: string;
  role?: string;
  points: Array<[number, number]>;
}

export interface LabGraphMarker {
  x: number;
  label?: string;
}

export interface LabGraph {
  schema_version: number;
  recipe_id: string;
  title: string;
  short_label: string;
  profile: string;
  kind: "line" | "scatter" | "histogram" | string;
  x_label: string;
  x_unit: string;
  y_label: string;
  y_unit: string;
  x_scale: "linear" | "log" | string;
  y_scale: "linear" | "log" | string;
  series: LabGraphSeries[];
  markers: LabGraphMarker[];
  status: string;
  notes: string[];
  limitations: string[];
  selected_by: string;
  recommended: boolean;
  computed_by?: string;
  algorithm_version?: string;
}

export interface LabGraphSelection {
  graph_profile: string;
  suggested_graphs: string[];
  graph_selection_source: string;
  graph_rationale?: string;
}

export interface World3DCameraPose {
  frame_index: number;
  timestamp_s: number;
  position: number[];
  rotation_w2c?: number[][];
}

export interface World3DObjectPoint {
  timestamp_s: number;
  position: number[] | null;
  status: string;
  confidence?: number;
}

export interface LabArcFit {
  arc_index: number;
  start_time_s: number;
  end_time_s: number;
  duration_s: number;
  point_count: number;
  terminal_bounce_time_s?: number | null;
  acceleration_y: number;
  gravity_magnitude: number;
  acceleration_unit: string;
  velocity_x_mean: number;
  speed_unit: string;
  r_squared_y: number;
  r_squared_x: number;
  residual_rms: number;
  fit_credible?: boolean;
  [key: string]: unknown;
}

export interface LabMotionModel {
  arc_fits?: LabArcFit[];
  gravity_fit?: {
    value: number;
    unit: string;
    arc_count: number;
    r_squared_median?: number;
    method?: string;
    [key: string]: unknown;
  } | null;
  restitution_fit?: {
    value: number;
    count: number;
    [key: string]: unknown;
  } | null;
  bounce_times_s?: number[];
  smoothing?: Record<string, unknown>;
  outlier_cleaning?: Record<string, unknown>;
  coordinate_frame?: string;
  length_unit?: string;
  [key: string]: unknown;
}

export interface World3D {
  schema_version: number;
  provider: string;
  status: string;
  requested_provider?: string;
  fallback_used?: boolean;
  provider_error?: string;
  world_frame?: {
    scale?: string;
    units?: string;
    scale_calibrated?: boolean;
    up_to_scale?: boolean;
    depth_recoverable?: boolean;
    note?: string;
    [key: string]: unknown;
  };
  camera?: {
    model?: string;
    intrinsics?: Record<string, unknown>;
    poses?: World3DCameraPose[];
    trajectory?: number[][];
  };
  point_cloud?: {
    count: number;
    points: number[][];
    colors: number[][];
    sampled_from?: number;
  };
  surface?: {
    rows: number;
    cols: number;
    points: number[][];
    colors: number[][];
  };
  object_trajectory?: World3DObjectPoint[];
  accuracy?: Record<string, unknown>;
  warnings?: string[];
  limitations?: string[];
  provenance?: Record<string, unknown>;
  timing_s?: number | null;
}

export interface VideoLabResult {
  schema_version: number;
  result_kind: string;
  analysis_id: string;
  video_id: string | null;
  mode: LabMode;
  source: {
    filename: string;
    width: number;
    height: number;
    fps: number;
    frame_count: number;
    duration_s: number;
  };
  selection: { bbox: number[] };
  tracking: {
    provider: string;
    status: string;
    time_basis: string;
    frame_count: number;
    tracked_frame_count: number;
    sampled_frame_count?: number;
    frame_stride?: number;
    start_time_s?: number;
    stop_reason?: string;
    processing_max_dim?: number;
    coverage: number;
    warnings: string[];
    sources: string[];
  };
  context?: LabContext | null;
  estimates?: LabContextEstimate[];
  series: LabSeries[];
  charts: LabChart[];
  graphs?: LabGraph[];
  graph_selection?: LabGraphSelection;
  motion_model?: LabMotionModel | null;
  world3d?: World3D;
  measurements: LabMeasurement[];
  events: Array<{ id: string; type: string; time_s: number; status: string }>;
  path: Array<[number, number, number]>;
  boxes: Array<[number, number, number, number, number]>;
  tracks?: Array<{
    id: string;
    points: Array<[number, number, number]>;
    mean_speed: number;
    drift_speed: number;
    duration_s: number;
  }>;
  domain_results: Record<string, unknown>;
  si_estimation?: SiEstimation | null;
  warnings: string[];
  limitations: string[];
  provenance: Record<string, unknown>;
  saved_at?: number | null;
  saved_request?: Record<string, unknown> | null;
}

export interface SavedAnalysisMeasurement {
  id: string | null;
  label: string | null;
  value: number;
  unit: string;
  status: string;
}

export interface SavedAnalysisSummary {
  schema_version: number;
  analysis_id: string;
  video_id: string | null;
  mode: LabMode;
  saved_at: number;
  filename: string;
  width?: number | null;
  height?: number | null;
  fps?: number | null;
  duration_s?: number | null;
  summary: string;
  content_type?: string | null;
  confidence_label?: string | null;
  confidence?: number | null;
  graph_profile?: string | null;
  measurements: SavedAnalysisMeasurement[];
  graph_count: number;
  has_3d: boolean;
  has_thumbnail: boolean;
}

export interface WorldRecord {
  analysis_id: string;
  revision: number;
  created_at: number;
  reason: string;
  parent_revision: number | null;
  changes: Array<Record<string, unknown>>;
  metadata: Record<string, unknown>;
  result: WorldEnvelope;
  [key: string]: unknown;
}
