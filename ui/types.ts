export type Mode = "classification" | "detection";
export type Block =
  | {type: "Conv2D"; filters: number; kernel: number; stride: number}
  | {type: "MaxPool"; size: number}
  | {type: "ReLU" | "Flatten"}
  | {type: "Dense"; units: number | "classes"};
export type Definition = { version: 1; blocks: Block[]; anchor_sizes?: number[]; roi_size?: number; head_features?: number };
export type WeightSource = { filename: string; sha256: string; architecture?: string };
export type ModelBundle = { id: string; filename: string; architecture: string; classes: string[] };
export type Goal = { metric: string; label: number | null; target: number };
export type Project = {
  custom_architecture?: Definition;
  template?: string;
  id: string;
  name: string;
  created: string;
  mode: Mode;
  classes: string[];
  description: string;
  decision: string;
  goals: Goal[];
  images?: number;
  rows?: number;
  experiments?: number;
};
export type Box = { label: number; xyxy: number[] };
export type TableProject = Omit<Project,"mode"> & {mode:"tabular";weight_example?:string};
export type StudioProject = Project | TableProject;
export type Media = {
  id: string;
  name: string;
  kind: "video" | "image";
  width: number;
  height: number;
  duration?: number;
  source: string | null;
  event_source?: string;
  time: number | null;
  notes: string;
  group: string;
  excluded: boolean;
  label: number | null;
  boxes: Box[];
  done: boolean;
};
export type Run = {
  architecture_revision?: string;
  architecture?: string;
  classes?: string[];
  training_seconds?: number;
  source_weights?: WeightSource;
  dataset_version?: string;
  id: string;
  created: string;
  status: string;
  version: string;
  device?: string;
  history: { epoch: number; loss: number; score: number; validation_loss?: number }[];
  best: number | null;
  stage: string;
  error?: string;
  threshold: number;
  locked: boolean;
  config: { epochs: number; device: string; seed: number; parent_run?: string; bundle_id?: string; layers?: string; random_init?: boolean };
  parity?: { frames: number };
};
export type TableRun = Pick<Run,"id"|"status"|"created"|"version"|"error"|"stage"> & {architecture:string;table_revision:number;optimizer_steps?:number;elapsed_seconds?:number};
export type TableDetail = {project:TableProject;table:import("./tabular").Dataset|null;runs:TableRun[]};
export type Detail = {
  small_detector: Definition | null;
  small_cnn: Definition | null;
  bundles: ModelBundle[];
  imported_weights: WeightSource[];
  version: string;
  practice_ids: string[];
  project: Project;
  media: Media[];
  runs: Run[];
  split: {
    parts: Record<string, string[]>;
    counts: Record<string, number[]>;
    groups: number;
    pending: number;
    blockers: { code: string; step: number; message: string; action: string }[];
    errors: string[];
  };
};
export type Row = {
  id: string;
  name: string;
  width: number;
  height: number;
  truth: number | Box[];
  pred: number | (Box & { score: number })[];
  score?: number;
  fp?: number;
  fn?: number;
};
export type CountLink = {
  kind: "fn" | "fp" | "confusion";
  text: string;
  count: number;
  actual?: number;
  predicted?: number;
};
export type Result = {
  architecture_revision?: string;
  definition?: Definition;
  architecture: string;
  source_weights: WeightSource | null;
  training_summary: {
    completed_epochs: number;
    selected_epoch: number | null;
    val: { correct: number; total: number } | null;
    test: { correct: number; total: number } | null;
  };
  explanation: { headline: string; links: CountLink[]; absent: string[] };
  comparison?: { threshold: number; fp: number; fn: number };
  rows: Row[];
  classes: string[];
  per: Record<string, number | null>[];
  summary: Record<string, number | null>;
  matrix: number[][] | null;
  mode: Mode;
  part: string;
  size: number;
  device: string;
  threshold: number;
  goals: (Goal & { actual: number | null; passed: boolean | null })[];
};
export const modes = {
  tabular: "Tabular data",
  classification: "Classification",
  detection: "Object detection",
};
export const architectureNames: Record<string, string> = {
  custom_cnn: "Custom CNN",
  custom_detector: "Custom Faster R-CNN",
  fasterrcnn_mobilenet_v3_large_fpn: "Faster R-CNN MobileNetV3 Large FPN",
  resnet18: "ResNet-18",
  mobilenet_v3_small: "MobileNetV3 Small",
  fasterrcnn_resnet50_fpn: "Faster R-CNN ResNet-50 FPN",
};
export const status: Record<string, string> = {
  training: "Training",
  ready: "Trained",
  validating: "Validation",
  exporting: "Evaluate & export",
  exported: "Export verified",
  stopped: "Stopped",
  failed: "Failed",
};
export const parts: Record<string, string> = {
  train: "Training",
  val: "Validation",
  test: "Test",
};
export const metricNames: Record<string, string> = {
  accuracy: "Accuracy",
  precision: "Precision",
  recall: "Recall",
  f1: "F1",
  map: "mAP",
  latency: "Inference time",
};
export const active = (r: Pick<Run,"status">) =>
  ["training", "validating", "exporting"].includes(r.status);
export const percent = (v: number | null | undefined) =>
  v == null
    ? "—"
    : (100 * v).toLocaleString("en-US", { maximumFractionDigits: 1 }) + "%";
export const value = (k: string, v: number | null | undefined) =>
  v == null ? "—" : k === "latency" ? v.toFixed(1) + " ms" : percent(v);
export const file = (id: string) => "/api/media/" + id + "/file";
export const date = (s: string) =>
  new Date(s).toLocaleString("en-US", {
    day: "2-digit",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
  });
export async function api<T>(
  url: string,
  method = "GET",
  data?: unknown,
): Promise<T> {
  const form = data instanceof FormData;
  const res = await fetch("/api/" + url, {
    method,
    headers: data && !form ? { "Content-Type": "application/json" } : undefined,
    body: form ? data : data === undefined ? undefined : JSON.stringify(data),
  });
  if (!res.ok) {
    const e = await res.json().catch(() => ({}));
    throw new Error(
      typeof e.detail === "string"
        ? e.detail
        : Array.isArray(e.detail)
          ? e.detail.map((x: { msg: string }) => x.msg).join(" · ")
          : "Request failed: " + res.status,
    );
  }
  return res.json();
}
export type Act = (
  work: () => Promise<unknown>,
  success?: string,
) => Promise<boolean>;
export type StageProps = {
  d: Detail;
  act: Act;
  busy: boolean;
  go: (s: number, run?: string) => void;
  runId: string;
  imageId?: string;
};
