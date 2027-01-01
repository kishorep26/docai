export type JobStatus = "queued" | "processing" | "needs_review" | "completed" | "failed";
export type DocType = "invoice" | "receipt" | "id_card" | "bank_statement" | "generic_form";

export const DOC_TYPES: DocType[] = [
  "invoice",
  "receipt",
  "id_card",
  "bank_statement",
  "generic_form",
];

export interface ValidationIssue {
  rule: string;
  severity: "error" | "warning";
  message: string;
  field: string | null;
}

export interface ConfidenceReport {
  score: number;
  components: Record<string, number>;
  needs_review: boolean;
  reasons: string[];
}

export interface JobResult {
  doc_type: DocType;
  data: Record<string, unknown>;
  uncertain_fields: string[];
  notes: string | null;
  classification: { confidence: number; reason: string };
  confidence: ConfidenceReport;
  timings_ms: Record<string, number>;
}

export interface Job {
  id: string;
  status: JobStatus;
  doc_type: DocType | null;
  confidence: number | null;
  result: JobResult | null;
  validation: ValidationIssue[] | null;
  usage: Record<string, unknown> | null;
  error: string | null;
  attempts: number;
  cached: boolean;
  /** Set while a queued job waits to be retried (e.g. the LLM provider rate-limited us). */
  next_attempt_at: string | null;
  document: { id: string; filename: string; content_type: string; size_bytes: number };
  reviews: { id: string; decision: string; reviewer: string; created_at: string }[];
  created_at: string;
}

export const TERMINAL: JobStatus[] = ["completed", "failed", "needs_review"];

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

/** What to tell the visitor. fetch() reports a lost connection as a TypeError. */
export function errorText(e: unknown): string {
  if (e instanceof ApiError) return e.message;
  if (e instanceof TypeError)
    return "The server could not be reached. Check your connection and try again.";
  return "Something went wrong. Try again in a minute.";
}

/** Same-origin calls to this app's route handlers; the API key never reaches the browser. */
async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const res = await fetch(path, { ...init, cache: "no-store" });
  if (!res.ok) {
    let detail = `The server had a problem (status ${res.status}). Try again in a minute.`;
    try {
      const body: unknown = await res.json();
      if (body && typeof body === "object" && "detail" in body) {
        const d = (body as { detail: unknown }).detail;
        detail = typeof d === "string" ? d : JSON.stringify(d);
      }
    } catch {
      // non-JSON error body
    }
    throw new ApiError(res.status, detail);
  }
  return (res.status === 204 ? undefined : await res.json()) as T;
}

export function submitDocument(source: { file: File } | { sample: string }, docType: DocType | "") {
  const form = new FormData();
  if ("file" in source) form.append("file", source.file);
  else form.append("sample", source.sample);
  if (docType) form.append("doc_type", docType);
  return request<Job>("/api/documents", { method: "POST", body: form });
}

export const getJob = (id: string) => request<Job>(`/api/jobs/${id}`);
export const processJob = (id: string) => request<Job>(`/api/jobs/${id}/process`, { method: "POST" });
export const deleteJob = (id: string) => request<void>(`/api/jobs/${id}`, { method: "DELETE" });
export const myJobIds = () => request<{ jobs: string[] }>("/api/session").then((r) => r.jobs);
export const documentUrl = (id: string) => `/api/jobs/${id}/document`;

export interface SearchHit {
  job_id: string;
  filename: string;
  doc_type: DocType;
  status: JobStatus;
  /** The best matching passage; matched words are wrapped in **two asterisks**. */
  snippet: string;
  party: string | null;
  doc_date: string | null;
  amount: number | null;
  currency: string | null;
}

export interface SearchResponse {
  query: string;
  /** How the API read the query: conditions it took out of the text and applied. */
  interpreted: {
    text: string;
    doc_types: string[];
    amount_min: number | null;
    amount_max: number | null;
    date_from: string | null;
    date_to: string | null;
    currency: string | null;
    corrections: Record<string, string>;
  };
  mode: "lexical" | "semantic" | "hybrid" | "filter";
  took_ms: number;
  hits: SearchHit[];
}

export const searchDocuments = (q: string) =>
  request<SearchResponse>(`/api/search?${new URLSearchParams({ q })}`);

export const reviewQueue = () => request<{ items: Job[] }>("/api/review").then((r) => r.items);

export function submitReview(
  id: string,
  body: { decision: "approve" | "correct" | "reject"; reviewer: string; corrected_data?: unknown },
) {
  return request<Job>(`/api/review/${id}`, {
    method: "POST",
    body: JSON.stringify(body),
    headers: { "Content-Type": "application/json" },
  });
}
