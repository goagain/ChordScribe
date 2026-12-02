// Typed client for the ChordScribe API (chordscribe/api/app.py).

export type Segment = [start: number, end: number, label: string];

export interface Stat { mean: number; lo: number; hi: number; n: number }

export interface RunSummary {
  run_id: string; name: string; created_at: string; git_sha: string | null;
  git_dirty: boolean; config_hash: string; dataset_hash: string; portable: boolean;
  items: number; metrics: Record<string, number | null>;
}

export interface ItemResult {
  id: string;
  tags: Record<string, string | null>;
  metrics: Record<string, number | null>;
  skipped: string | null;
  regenerated: boolean;
  window_s: number | null;
  runtime_s: number | null;
  extra: Record<string, unknown>;
}

export interface EvalRun {
  run_id: string; name: string; created_at: string; git_sha: string | null;
  config_hash: string; dataset_hash: string; portable: boolean; max_duration_s: number;
  items: ItemResult[];
  summary: Record<string, Record<string, Stat | null>>;
}

export interface Verdict {
  metric: string; baseline: number | null; current: number | null;
  delta: Stat | null; verdict: "pass" | "warn" | "fail" | "improved" | "n/a";
}

export interface Comparison {
  gate: { passed: boolean; compared_items: string[]; verdicts: Verdict[] };
  items: { id: string; a: Record<string, number | null>; b: Record<string, number | null> }[];
  config_changed: boolean;
}

export interface Correction {
  kind: "chord" | "key"; segment_id: number | null; start: number | null; end: number | null;
  before: string; after: string; candidates: string[]; acoustic_confidence: number | null;
  llm_confidence: number; rationale: string; applied: boolean; reject_reason: string | null;
  model: string; prompt: string | null; tool_calls: number;
}

export interface Review { verdict: "accept" | "reject"; note: string | null; reviewed_at: string }

export interface ItemDetail {
  result: ItemResult;
  window_s: number;
  reference: { chords: Segment[]; key: string; beats: number[]; label_quality: string };
  predicted: Segment[] | null;
  raw: Segment[] | null;
  corrections: Correction[];
  reviews: Record<string, Review>;
}

export interface JobOptions {
  agent: boolean; explain: boolean; explain_language: string;
  separation: "demucs" | "passthrough" | null;
  melody_source: "auto" | "vocals" | "other" | "mixture";
  instrument: string; start_s: number; audio_stream: number | null;
}

export interface Job {
  id: string; status: "queued" | "running" | "done" | "failed"; phase: string;
  created_at: string; updated_at: string; filename: string; duration_s: number | null;
  options: JobOptions; error: string | null; gpu_route: string | null; files: string[];
  summary: {
    key?: string; tempo_bpm?: number; time_signature?: string; chords?: Segment[];
    melody_notes?: number; patterns?: string[]; corrections?: number | null;
    llm_cost_usd?: number | null; separate_device?: string | null;
  };
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail ?? detail; } catch { /* not JSON */ }
    throw new Error(`${res.status}: ${detail}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  runs: () => request<RunSummary[]>("/api/evals/runs"),
  run: (id: string) => request<EvalRun>(`/api/evals/runs/${encodeURIComponent(id)}`),
  compare: (a: string, b: string) =>
    request<Comparison>(`/api/evals/compare?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`),
  item: (run: string, item: string) =>
    request<ItemDetail>(`/api/evals/runs/${encodeURIComponent(run)}/items/${encodeURIComponent(item)}`),
  review: (run: string, item: string, index: number, verdict: "accept" | "reject", note: string) =>
    request<{ ok: boolean }>(
      `/api/evals/runs/${encodeURIComponent(run)}/items/${encodeURIComponent(item)}/corrections/${index}/review`,
      { method: "POST", headers: { "content-type": "application/json" },
        body: JSON.stringify({ verdict, note: note || null }) }),
  audioUrl: (item: string) => `/api/evals/items/${encodeURIComponent(item)}/audio`,
  jobs: () => request<Job[]>("/api/jobs"),
  job: (id: string) => request<Job>(`/api/jobs/${id}`),
  createJob: (file: File, options: Partial<JobOptions>) => {
    const form = new FormData();
    form.append("file", file);
    form.append("options", JSON.stringify(options));
    return request<Job>("/api/jobs", { method: "POST", body: form });
  },
  fileUrl: (job: string, name: string) => `/api/jobs/${job}/files/${name}`,
};
