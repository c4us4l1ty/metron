"use client";

import * as React from "react";
import { CheckCircle2, HelpCircle, Layers, Loader2, RefreshCw, ShieldAlert } from "lucide-react";
import { api } from "@/lib/api";
import { PageOcean } from "@/components/page-ocean";
import { cn } from "@/lib/utils";

interface ClaimRecord {
  id: string;
  statement: string;
  status: string;
  effective_status?: string;
  assumptions?: string[];
  falsifiers?: string[];
}

interface KnowledgeSummary {
  analysis_id: string;
  revision: number;
  source_kind: string;
  domain: string | null;
  operation: string | null;
  updated_at: number;
  counts: { claims: number; challenged_claims: number; derivation_nodes: number };
}

interface KnowledgeRecord {
  analysis_id: string;
  revision: number;
  source_kind: string;
  domain: string | null;
  operation: string | null;
  claims: ClaimRecord[];
  common_evidence: Record<string, unknown>;
}

function plainStatus(status: string): { label: string; tone: string } {
  const value = status || "supported";
  if (value === "challenged") return { label: "Disputed", tone: "bg-rose-400/12 text-rose-300" };
  if (value === "indeterminate") return { label: "Not enough data", tone: "bg-amber-400/12 text-amber-300" };
  if (value === "supported_under_assumptions") return { label: "Supported with assumptions", tone: "bg-emerald-400/12 text-emerald-300" };
  if (value === "supported") return { label: "Supported", tone: "bg-emerald-400/12 text-emerald-300" };
  return { label: value.replace(/_/g, " "), tone: "bg-sky-400/12 text-sky-300" };
}

export default function KnowledgePage() {
  const [records, setRecords] = React.useState<KnowledgeSummary[]>([]);
  const [selectedId, setSelectedId] = React.useState("");
  const [record, setRecord] = React.useState<KnowledgeRecord | null>(null);
  const [loading, setLoading] = React.useState(true);
  const [recordLoading, setRecordLoading] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);

  const loadRecord = React.useCallback(async (analysisId: string) => {
    if (!analysisId) return;
    setSelectedId(analysisId);
    setRecordLoading(true);
    setError(null);
    try {
      setRecord(await api<KnowledgeRecord>(`/v1/knowledge/records/${encodeURIComponent(analysisId)}`));
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setRecordLoading(false);
    }
  }, []);

  const loadRecords = React.useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const response = await api<{ records: KnowledgeSummary[] }>("/v1/knowledge/records", { query: { limit: 100 } });
      setRecords(response.records ?? []);
      const queryId = new URLSearchParams(window.location.search).get("analysis_id");
      const first = queryId || response.records?.[0]?.analysis_id || "";
      if (first) await loadRecord(first);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setLoading(false);
    }
  }, [loadRecord]);

  React.useEffect(() => {
    void loadRecords();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div className="relative min-h-[calc(100vh-96px)] pb-2">
      <PageOcean opacity={0.46} />
      <div className="relative z-10 mx-auto w-full max-w-6xl">
        <div className="mb-5 flex flex-wrap items-end justify-between gap-3 animate-fade-up">
          <div>
            <h1 className="text-2xl font-semibold tracking-tight text-white">Evidence &amp; claims</h1>
            <p className="mt-1 text-xs text-white/45">
              A plain list of what each result supports — and where it needs assumptions.
            </p>
          </div>
          <button
            type="button"
            onClick={() => void loadRecords()}
            className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.08] bg-white/[0.03] px-3 py-1.5 text-[11px] text-white/55 transition-colors hover:text-white"
          >
            <RefreshCw className={cn("size-3.5", loading && "animate-spin")} /> Refresh
          </button>
        </div>

        {error ? (
          <div className="mb-3 rounded-xl border border-rose-400/25 bg-rose-400/10 px-3 py-2 text-[11px] text-rose-200">{error}</div>
        ) : null}

        <div className="grid gap-4 lg:grid-cols-[minmax(0,320px)_minmax(0,1fr)]">
          <div className="rounded-[22px] border border-white/[0.07] bg-[#161619]/85 p-3 backdrop-blur animate-fade-up">
            <div className="flex items-center justify-between px-1.5 pb-2">
              <span className="text-[10px] font-medium uppercase tracking-[0.14em] text-white/35">Results</span>
              <span className="text-[10px] text-white/30">{records.length} saved</span>
            </div>
            <div className="scrollbar-thin max-h-[calc(100vh-260px)] space-y-1.5 overflow-y-auto pr-0.5">
              {records.map((item) => (
                <button
                  key={item.analysis_id}
                  type="button"
                  onClick={() => void loadRecord(item.analysis_id)}
                  className={cn(
                    "w-full rounded-xl border px-3 py-2 text-left transition-colors",
                    selectedId === item.analysis_id
                      ? "border-white/35 bg-white/[0.07]"
                      : "border-white/[0.05] bg-white/[0.02] hover:border-white/[0.12]",
                  )}
                >
                  <div className="truncate text-[11.5px] font-medium text-white/85">
                    {item.domain || item.source_kind || "Analysis"}
                    {item.operation ? ` · ${item.operation.replace(/_/g, " ")}` : ""}
                  </div>
                  <div className="mt-1 flex items-center gap-2 text-[10px] text-white/35">
                    <span>{item.counts.claims} claim{item.counts.claims === 1 ? "" : "s"}</span>
                    <span>·</span>
                    <span className="truncate">{item.analysis_id}</span>
                  </div>
                </button>
              ))}
              {!loading && records.length === 0 ? (
                <p className="rounded-xl border border-dashed border-white/[0.07] px-3 py-6 text-center text-[11px] leading-relaxed text-white/35">
                  Nothing here yet. Run an analysis in the Lab or a science example.
                </p>
              ) : null}
              {loading && records.length === 0 ? (
                <div className="space-y-2">
                  {Array.from({ length: 4 }).map((_, index) => (
                    <div key={index} className="h-[52px] rounded-xl shimmer" />
                  ))}
                </div>
              ) : null}
            </div>
          </div>

          <div className="rounded-[22px] border border-white/[0.07] bg-[#161619]/85 p-5 backdrop-blur animate-fade-up stagger-2">
            {recordLoading && !record ? (
              <div className="flex items-center gap-2 text-xs text-white/40">
                <Loader2 className="size-4 animate-spin" /> Loading…
              </div>
            ) : record ? (
              <>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2.5">
                    <div className="flex size-9 items-center justify-center rounded-xl border border-white/[0.08] bg-white/[0.03] text-emerald-300">
                      <Layers className="size-4" />
                    </div>
                    <div>
                      <h2 className="text-[14px] font-medium capitalize text-white/90">
                        {record.domain || record.source_kind}
                        {record.operation ? ` · ${record.operation.replace(/_/g, " ")}` : ""}
                      </h2>
                      <p className="text-[10px] text-white/35">Revision {record.revision}</p>
                    </div>
                  </div>
                  <span className="rounded-full border border-white/[0.07] bg-white/[0.03] px-2.5 py-1 text-[10px] text-white/40">
                    {record.claims?.length ?? 0} claim{record.claims?.length === 1 ? "" : "s"}
                  </span>
                </div>

                <div className="mt-4 space-y-2.5">
                  {(record.claims ?? []).map((claim) => {
                    const status = plainStatus(claim.effective_status || claim.status);
                    return (
                      <div key={claim.id} className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-3.5">
                        <div className="flex items-start justify-between gap-3">
                          <p className="text-[12.5px] leading-relaxed text-white/85">{claim.statement}</p>
                          <span className={cn("inline-flex shrink-0 items-center gap-1 rounded-lg px-2 py-1 text-[10px] font-medium", status.tone)}>
                            {status.label === "Disputed" ? (
                              <ShieldAlert className="size-3" />
                            ) : status.label.startsWith("Supported") ? (
                              <CheckCircle2 className="size-3" />
                            ) : (
                              <HelpCircle className="size-3" />
                            )}
                            {status.label}
                          </span>
                        </div>
                        {(claim.assumptions?.length ?? 0) > 0 ? (
                          <p className="mt-2 text-[10px] leading-relaxed text-white/35">
                            Assumes: {claim.assumptions!.slice(0, 2).join("; ")}
                          </p>
                        ) : null}
                      </div>
                    );
                  })}
                  {!record.claims?.length ? (
                    <p className="rounded-xl border border-dashed border-white/[0.07] px-4 py-8 text-center text-xs text-white/35">
                      No claims were recorded for this result.
                    </p>
                  ) : null}
                </div>

                <p className="mt-4 text-[10px] leading-relaxed text-white/28">
                  Claims never invent evidence: if the data cannot settle a question, the status says so.
                </p>
              </>
            ) : (
              <div className="flex min-h-[240px] flex-col items-center justify-center text-center">
                <Layers className="size-7 text-white/20" />
                <p className="mt-3 text-xs text-white/35">Pick a result on the left to see its claims.</p>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
