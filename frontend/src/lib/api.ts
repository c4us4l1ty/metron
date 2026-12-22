"use client";

import type { ErrorEnvelope } from "./types";

const DEFAULT_BASE = process.env.NEXT_PUBLIC_METRON_API_URL || "";
const BASE_KEY = "metron.apiBaseUrl";
const API_KEY = "metron.apiKey";

export class ApiError extends Error {
  status: number;
  code: string;
  details?: unknown;

  constructor(status: number, code: string, message: string, details?: unknown) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

export function getApiBase(): string {
  if (typeof window === "undefined") return DEFAULT_BASE;
  return window.localStorage.getItem(BASE_KEY) || DEFAULT_BASE;
}

export function setApiBase(value: string): void {
  if (typeof window === "undefined") return;
  const cleaned = value.trim().replace(/\/+$/, "");
  if (cleaned) window.localStorage.setItem(BASE_KEY, cleaned);
  else window.localStorage.removeItem(BASE_KEY);
}

export function getApiKey(): string {
  if (typeof window === "undefined") return process.env.NEXT_PUBLIC_METRON_API_KEY || "";
  return window.localStorage.getItem(API_KEY) || process.env.NEXT_PUBLIC_METRON_API_KEY || "";
}

export function setApiKey(value: string): void {
  if (typeof window === "undefined") return;
  const cleaned = value.trim();
  if (cleaned) window.localStorage.setItem(API_KEY, cleaned);
  else window.localStorage.removeItem(API_KEY);
}

/** Flatten an error `details` payload into one human-readable line so a
 *  failure never collapses to a bare status code in the UI. */
function describeDetails(details: unknown): string | null {
  if (details === null || details === undefined) return null;
  if (typeof details === "string") return details.trim() || null;
  const flatten = (entry: unknown): string | null => {
    if (entry && typeof entry === "object" && !Array.isArray(entry)) {
      const record = entry as Record<string, unknown>;
      const location = Array.isArray(record.loc) ? record.loc.join(".") : "";
      const message = typeof record.msg === "string" ? record.msg : "";
      if (location && message) return `${location}: ${message}`;
      if (message) return message;
      return null;
    }
    return typeof entry === "string" ? entry : null;
  };
  let text: string | null = null;
  if (Array.isArray(details)) {
    const parts = details.map(flatten).filter((part): part is string => Boolean(part));
    text = parts.length ? parts.join("; ") : null;
  } else if (typeof details === "object") {
    const record = details as Record<string, unknown>;
    const nested = record.error && typeof record.error === "object" ? (record.error as Record<string, unknown>) : record;
    if (typeof nested.message === "string") text = nested.message;
    else if (typeof nested.detail === "string") text = nested.detail;
  } else {
    text = String(details);
  }
  if (!text) return null;
  return text.length > 400 ? `${text.slice(0, 397)}…` : text;
}

type QueryValue = string | number | boolean | null | undefined;

export function apiUrl(path: string, query?: Record<string, QueryValue>): string {
  const base = getApiBase().replace(/\/+$/, "");
  // Same-origin requests (empty base) stay relative: Next rewrites proxy
  // /v1 and /health to the API, which keeps the browser free of CORS and
  // works for any host the dashboard is served from — not just localhost.
  // `new URL(relative)` would throw, so relative targets are joined by hand.
  const target = path.startsWith("http") || !base ? path : `${base}${path}`;
  if (!query) return target;
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(query)) {
    if (value !== undefined && value !== null && value !== "") {
      params.set(key, String(value));
    }
  }
  const encoded = params.toString();
  if (!encoded) return target;
  return `${target}${target.includes("?") ? "&" : "?"}${encoded}`;
}

export async function api<T = unknown>(
  path: string,
  options: {
    method?: string;
    body?: unknown;
    formData?: FormData;
    query?: Record<string, QueryValue>;
    signal?: AbortSignal;
  } = {},
): Promise<T> {
  const headers: Record<string, string> = { Accept: "application/json" };
  const key = getApiKey();
  if (key) headers["X-API-Key"] = key;
  let payload: BodyInit | undefined;
  if (options.formData) {
    payload = options.formData;
  } else if (options.body !== undefined) {
    headers["Content-Type"] = "application/json";
    payload = JSON.stringify(options.body);
  }
  let response: Response;
  try {
    response = await fetch(apiUrl(path, options.query), {
      method: options.method || (payload ? "POST" : "GET"),
      headers,
      body: payload,
      signal: options.signal,
      cache: "no-store",
    });
  } catch (error) {
    throw new ApiError(
      0,
      "network_error",
      `Could not reach Metron${getApiBase() ? ` at ${getApiBase()}` : ""}. Is the API running?`,
      error instanceof Error ? error.message : String(error),
    );
  }
  const text = await response.text();
  let parsed: unknown = null;
  if (text) {
    try {
      parsed = JSON.parse(text);
    } catch {
      parsed = text;
    }
  }
  if (!response.ok) {
    const envelope = parsed as Partial<ErrorEnvelope> | null;
    const error = envelope && typeof envelope === "object" && "error" in envelope ? envelope.error : null;
    if (error && typeof error === "object") {
      const details = (error as { details?: unknown }).details;
      const base = String(error.message || `Request failed with status ${response.status}`);
      const extra = describeDetails(details);
      throw new ApiError(
        response.status,
        String(error.code || "http_error"),
        extra && !base.includes(extra) ? `${base} — ${extra}` : base,
        details,
      );
    }
    // A proxy or ASGI server can answer with an HTML body; keep it readable.
    const rawFallback = typeof parsed === "string" ? parsed.trim() : "";
    const fallback = rawFallback
      ? rawFallback.length > 300
        ? `${rawFallback.slice(0, 300)}…`
        : rawFallback
      : `Request failed with status ${response.status}`;
    const extra = describeDetails(parsed);
    throw new ApiError(
      response.status,
      "http_error",
      extra && !fallback.includes(extra) ? `${fallback} — ${extra}` : fallback,
      parsed,
    );
  }
  return parsed as T;
}

export async function downloadArtifact(path: string, filename: string): Promise<void> {
  const headers: Record<string, string> = {};
  const key = getApiKey();
  if (key) headers["X-API-Key"] = key;
  const response = await fetch(apiUrl(path), { headers, cache: "no-store" });
  if (!response.ok) {
    throw new ApiError(response.status, "download_failed", `Download failed with status ${response.status}`);
  }
  const blob = await response.blob();
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}
