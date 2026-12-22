export type WorkspaceId =
  | "overview"
  | "hybrid"
  | "datasets"
  | "conversations"
  | "tuning"
  | "data"
  | "tokenizer"
  | "config"
  | "probe"
  | "mission"
  | "eval"
  | "surgery"
  | "export"
  | "guide";

export interface ProjectSummary {
  name: string;
  path: string;
  presets: { model?: string; language?: string };
  runs_count: number;
  artifacts_count: number;
  active: boolean;
}

export interface HardwareProbe {
  device: string;
  available: boolean;
  name?: string;
  bus?: string;
  uuid?: string;
  compute_capability?: string;
  total_bytes?: number;
  used_bytes?: number;
  free_bytes?: number;
  driver?: string;
  cuda_driver_api?: string;
  temperature_c?: number;
  power_w?: number;
  sm_mhz?: number;
  gpu_util_pct?: number;
  throttle_reasons?: number;
  roofline?: { memory_gb_s?: number; fp32_tflops?: number } | null;
  error?: string;
}

export interface PluginDescriptor {
  name: string;
  description: string;
  parameters: {
    type: string;
    properties?: Record<string, any>;
    required?: string[];
  };
  languages: string[];
  hardware: string[];
}

export interface CalculatorAnalysis {
  parameters: {
    total: number;
    non_embedding: number;
    matrix_2d: number;
    other_params: number;
    tied_embeddings: boolean;
    vocab_size: number;
    per_layer: number;
    loop_count?: number;
    effective_depth?: number;
    mtp_num_predict?: number;
    breakdown: Record<string, Record<string, number>>;
  };
  flops: {
    seq_len: number;
    approx_6n_total: number;
    approx_6n_non_embed: number;
    linear_flops_per_tok: number;
    lm_head_flops_per_tok: number;
    attention_flops_per_tok: number;
    exact_flops_per_tok: number;
    total_training_flops_exact: number;
    total_training_flops_6n: number;
  };
  vram: {
    gpu_vram_gb: number;
    safety_limit_gb: number;
    total_bytes: number;
    total_gb: number;
    fits_safety: boolean;
    fits_physical: boolean;
    micro_batch_size: number;
    effective_grad_checkpointing: string;
    compute_dtype: string;
    fp8_backend: string;
    vocab_fp8_aligned: boolean;
    all_dims_fp8_aligned: boolean;
    components: Array<{ name: string; bytes: number; gb: number }>;
  };
}

export interface ScalarPoint {
  step: number;
  tokens_seen: number;
  wall_time_s: number;
  value: number;
  is_incident?: boolean;
}

export interface JobProgress {
  phase: string;
  phase_label: string;
  step_index: number;
  step_total: number;
  message: string;
  current: number | null;
  total: number | null;
  unit: string;
  phase_pct: number | null;
  overall_pct: number | null;
  rate: number | null;
  elapsed_s: number | null;
  phase_elapsed_s: number | null;
  eta_s: number | null;
  eta_scope: "phase" | "job";
  indeterminate: boolean;
  details: Record<string, any>;
  updated_at: number;
}

export interface RunSummary {
  id: string;
  name: string;
  mode: string;
  model_preset: string;
  language_preset: string;
  status: string;
  parent_checkpoint_id: string | null;
  device: string;
  pid: number | null;
  alive: boolean;
  config_yaml: string;
  started_at: string;
  updated_at: string;
  finished_at: string | null;
  latest_step: number;
  latest_tokens: number;
  latest_metrics: Record<string, number>;
  env: Record<string, any>;
  job_id?: string | null;
  progress?: JobProgress | null;
}

export interface JobStatus {
  job_id: string;
  kind: string;
  run_id?: string | null;
  pid?: number | null;
  alive?: boolean;
  status: string;
  started_at: number;
  updated_at: number;
  finished_at?: number | null;
  progress?: JobProgress | null;
  result?: any;
  error?: { type: string; message: string; traceback?: string; hardware?: any } | null;
}

export interface StorageBucketInfo {
  key: string;
  label: string;
  path: string;
  default_path: string;
  is_custom: boolean;
  used_bytes: number;
  drive: string;
  free_bytes: number | null;
  total_bytes: number | null;
  exists: boolean;
}

export interface StorageDatasetSourceInfo {
  name: string;
  parquet_glob: string;
  resolved_path: string;
  drive: string;
  file_count: number;
  total_bytes: number;
  text_column: string;
  exists: boolean;
}

export interface StorageOverview {
  project_dir: string;
  drives: Array<{
    drive: string;
    path: string;
    free_bytes: number;
    total_bytes: number;
    used_bytes: number;
  }>;
  buckets: Record<string, StorageBucketInfo>;
  dataset_sources?: StorageDatasetSourceInfo[];
  storage_config: {
    artifacts_dir?: string | null;
    checkpoints_dir?: string | null;
    exports_dir?: string | null;
    scratch_dir?: string | null;
  };
  reclaimable_clean_bytes: number;
  has_pack: boolean;
}

export interface ActionResourceEstimate {
  action: string;
  target_bucket: string;
  target_path: string;
  target_drive: string;
  target_free_bytes: number | null;
  target_total_bytes: number | null;
  scratch_path?: string;
  scratch_drive?: string;
  scratch_free_bytes?: number | null;
  scratch_peak_bytes?: number;
  peak_disk_bytes: number;
  final_disk_bytes: number;
  streaming_alt_bytes?: number;
  per_checkpoint_bytes?: number;
  dataset_read_drives?: string[];
  dataset_disk_bytes?: number;
  ram_bytes: number | null;
  vram_bytes: number | null;
  gpu_vram_bytes: number | null;
  fits_drive: boolean;
  fits_vram: boolean;
  tight_drive: boolean;
  warning: string | null;
  note: string;
  source_footprint?: {
    source_status: string;
    source_files: number;
    source_bytes: number;
    source_rows: number;
    source_drives: string[];
    source_message?: string | null;
  };
  breakdown?: Array<{ label: string; bytes: number }>;
}

export interface LogEntry {
  ts: number;
  level: string;
  job_id?: string;
  run_id?: string | null;
  message: string;
  extra?: Record<string, any>;
}

export interface WsEnvelope {
  channel: "hw" | "metrics.t0" | "metrics.t1" | "metrics.t2" | "jobs" | "incidents" | "logs" | "queue";
  run_id: string | null;
  ts: number;
  payload: any;
}

export type QueueState =
  | "QUEUED"
  | "PROVISIONING"
  | "SYNCING_IN"
  | "RUNNING"
  | "SYNCING_OUT"
  | "TEARDOWN"
  | "COMPLETED"
  | "FAILED"
  | "CANCELLED"
  | "PREEMPTED";

export type QueueTaskKind = "prep" | "tokenize" | "pack" | "pretrain" | "sft" | "eval" | "export";

export interface QueueLimits {
  max_runtime_minutes?: number | null;
  idle_timeout_minutes?: number | null;
  max_budget_usd?: number | null;
  max_compute_units?: number | null;
  keep_alive_on_failure?: boolean;
}

export interface QueueTelemetry {
  job_id: string;
  ts: number;
  phase: string;
  progress_pct?: number | null;
  step?: number | null;
  loss?: number | null;
  val_bpb?: number | null;
  tok_per_sec?: number | null;
  vram_gb?: number | null;
  eta_sec?: number | null;
  checkpoint_uri?: string | null;
}

export interface QueueJob {
  id: string;
  project: string;
  kind: QueueTaskKind;
  spec: { version: number; job_id: string; config_sha256: string; task: Record<string, any> } | null;
  limits: QueueLimits | null;
  provider_id: string;
  storage_id: string;
  depends_on: string | null;
  resumed_from: string | null;
  state: QueueState;
  outcome: QueueState | null;
  created_at: number;
  updated_at: number;
  started_at: number | null;
  finished_at: number | null;
  last_progress_at: number | null;
  cancel_requested_at: number | null;
  handle: Record<string, any>;
  telemetry: QueueTelemetry | null;
  cursor: number;
  checkpoint_uri: string | null;
  error: string | null;
  target_options: Record<string, any>;
}

export interface QueueJobEvent {
  seq: number;
  job_id: string;
  ts: number;
  type: string;
  payload: Record<string, any>;
}

export interface QueueProviderInfo {
  id: string;
  kind: string;
  max_concurrent: number;
  enabled: boolean;
  config: Record<string, any>;
  registered: boolean;
  configured: boolean;
  has_credentials: boolean;
  credential_summary: Record<string, string>;
  quota: Record<string, any> | null;
  active_instances_count: number;
}

export interface QueueStorageTarget {
  id: string;
  kind: "local" | "hf_hub" | "s3_compatible" | "gdrive";
  uri: string;
  config: Record<string, any>;
  registered: boolean;
  has_credentials: boolean;
  credential_summary: Record<string, string>;
}

export interface QueueRemoteInstance {
  provider_id: string;
  instance_id: string;
  job_id: string;
  status: string;
  last_seen_at: number;
  teardown_verified_at: number | null;
}

export interface OrphanInstance {
  provider_id: string;
  instance_id: string;
  label: string;
  gpu_name: string;
  status: string;
  dph_total: number;
}

export interface VastOffer {
  id: number;
  gpu_name: string;
  num_gpus: number;
  vram_gb: number;
  cpu_cores: number;
  ram_gb: number;
  disk_gb: number;
  dph_total: number;
  min_bid: number | null;
  reliability: number;
  inet_down_mbps: number;
  inet_up_mbps: number;
  geolocation: string;
  verified: boolean;
  interruptible: boolean;
}

export interface VastInstance {
  id: number;
  label: string;
  status: string;
  gpu_name: string;
  num_gpus: number;
  disk_gb: number;
  ssh_host: string;
  ssh_port: number | null;
  dph_total: number;
  image: string;
  volume_id: number | null;
}

export interface VastVolume {
  id: number;
  name: string;
  size_gb: number;
  status: string;
  machine_id: number | null;
  dph: number;
}

export interface QueueSubmission {
  task: Record<string, any>;
  provider_id?: string;
  storage_id?: string;
  depends_on?: string | null;
  limits?: QueueLimits;
  target_options?: Record<string, any>;
}

export interface PreflightResult {
  provider_id: string;
  resolved_provider_id: string;
  storage_id: string;
  estimate: {
    transfer_bytes: number;
    vram_fits: boolean | null;
    hourly_rate: number;
    unit: string;
    total: number | null;
    vram_required_gb: number | null;
    estimated_duration_hours: number | null;
    warnings: string[];
  };
  limits: QueueLimits;
}

export interface DiscoveredDatasetFolder {
  relative_dir: string;
  abs_path: string;
  suggested_name: string;
  file_count: number;
  total_file_bytes: number;
  total_rows: number;
  columns: Array<{ name: string; dtype: string; is_string: boolean }>;
  string_columns: string[];
  recommended_text_column: string | null;
}

export interface PresetDriftDiff {
  field: string;
  path: string;
  preset_value: any;
  actual_value: any;
}

export interface PresetDriftInfo {
  preset: string;
  modified: boolean;
  display_label: string;
  diffs: PresetDriftDiff[];
  preset_params: number | null;
  actual_params: number;
}

export interface ProjectOverviewStage {
  step_number?: number;
  id: string;
  label: string;
  workspace: WorkspaceId;
  status: "completed" | "in_progress" | "ready" | "pending";
  progress_pct: number;
  eta_seconds: number;
  eta_source: "live" | "last_run" | "probe" | "estimated" | "done";
  detail: string;
}

export interface TrainingRunProgress {
  state: "running" | "paused" | "failed" | "completed" | "idle";
  is_live: boolean;
  active_jobs_count: number;
  run_id: string | null;
  run_name: string | null;
  step: number;
  tokens_seen: number;
  target_tokens: number;
  progress_pct: number;
  live_tok_per_s: number | null;
  last_run_tok_per_s: number | null;
  probe_tok_per_s: number | null;
  live_eta_seconds: number | null;
  estimated_eta_seconds: number | null;
  throughput_source: "live" | "last_run" | "probe" | "estimated";
  latest_loss: number | null;
  latest_val_bpb: number | null;
  loss_series: Array<{ step: number; tokens_seen: number; value: number }>;
  bpb_series: Array<{ step: number; tokens_seen: number; value: number }>;
  runs_count: number;
}

export interface ProjectOverviewData {
  project: ProjectSummary & {
    disk_free_bytes?: number | null;
    disk_total_bytes?: number | null;
  };
  preset_drift?: PresetDriftInfo;
  architecture: {
    d_model: number;
    n_layers: number;
    n_heads: number;
    n_kv_heads: number;
    head_dim: number;
    mlp_hidden_dim: number;
    vocab_size: number;
    seq_len: number;
    loop_count: number;
    mtp_num_predict: number;
    device: string;
    compute_dtype: string;
  };
  calculator: CalculatorAnalysis;
  stages: ProjectOverviewStage[];
  pipeline_progress?: {
    completed_steps: number;
    total_steps: number;
    stages: ProjectOverviewStage[];
  };
  model_completion_pct: number;
  total_remaining_eta_seconds: number;
  training_run_progress?: TrainingRunProgress;
  training_progress: {
    tokens_seen: number;
    target_tokens: number;
    progress_pct: number;
    latest_step: number;
    latest_loss: number | null;
    latest_val_bpb: number | null;
    tok_per_s: number | null;
    eta_source: "live" | "last_run" | "probe" | "estimated";
    loss_series: Array<{ step: number; tokens_seen: number; value: number }>;
    bpb_series: Array<{ step: number; tokens_seen: number; value: number }>;
    runs_count: number;
    active_run: Record<string, any> | null;
  };
  queue_summary: {
    queued: number;
    active: number;
    completed: number;
    failed: number;
    preempted: number;
  };
  hardware: HardwareProbe;
  environment: Record<string, any>;
}
