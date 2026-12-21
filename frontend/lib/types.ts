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
