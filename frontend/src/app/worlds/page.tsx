"use client";

import * as React from "react";
import Link from "next/link";
import { Boxes, Loader2, RefreshCw, Trash2 } from "lucide-react";
import { api } from "@/lib/api";
import type { WorldRecord, WorldSummary } from "@/lib/types";
import { PageOcean } from "@/components/page-ocean";
import { cn, formatTime } from "@/lib/utils";

export default function WorldsPage() {
  const [worlds, setWorlds] = React.useState<WorldSummary[]>([]);
  const [selectedId, setSelectedId] = React.useState("");
  const [record, setRecord] = React.useState<WorldRecord | null>(null);
  const [loading, setLoading] = React.useState(true);
  const [recordLoading, setRecordLoading] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);

  const loadRecord = React.useCallback(async (analysisId: string) => {
    if (!analysisId) return;
    setSelectedId(analysisId);
    setRecordLoading(true);
    setError(null);
    try {
      setRecord(await api<WorldRecord>(`/v1/worlds/${encodeURIComponent(analysisId)}`));
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setRecordLoading(false);
    }
  }, []);

  const loadWorlds = React.useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const response = await api<{ worlds: WorldSummary[] }>("/v1/worlds", { query: { limit: 60 } });
      const next = response.worlds ?? [];
      setWorlds(next);
      if (!selectedId && next[0]) void loadRecord(next[0].analysis_id);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setLoading(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [loadRecord, selectedId]);

  React.useEffect(() => {
    void loadWorlds();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const remove = async (analysisId: string) => {
    try {
      await api(`/v1/worlds/${encodeURIComponent(analysisId)}`, { method: "DELETE" });
      setWorlds((current) => current.filter((item) => item.analysis_id !== analysisId));
      if (selectedId === analysisId) {
        setSelectedId("");
        setRecord(null);
      }
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    }
  };

  return (
    <div className="relative min-h-[calc(100vh-96px)] pb-2">
      <PageOcean opacity={0.48} />
      <div className="relative z-10 mx-auto w-full max-w-6xl">
        <div className="mb-5 flex flex-wrap items-end justify-between gap-3 animate-fade-up">
          <div>
            <h1 className="text-2xl font-semibold tracking-tight text-white">3D worlds</h1>
            <p className="mt-1 text-xs text-white/45">Saved scenes reconstructed from your videos.</p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => void loadWorlds()}
              className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.08] bg-white/[0.03] px-3 py-1.5 text-[11px] text-white/55 transition-colors hover:text-white"
            >
              <RefreshCw className={cn("size-3.5", loading && "animate-spin")} /> Refresh
            </button>
            <Link
              href="/lab"
              className="rounded-full bg-white px-3.5 py-1.5 text-[11px] font-medium text-[#0c1424] transition-colors hover:bg-white/90"
            >
              New scene
            </Link>
          </div>
        </div>

        {error ? (
          <div className="mb-3 rounded-xl border border-rose-400/25 bg-rose-400/10 px-3 py-2 text-[11px] text-rose-200">{error}</div>
        ) : null}

        {worlds.length === 0 && !loading ? (
          <div className="flex flex-col items-center justify-center rounded-[24px] border border-dashed border-white/[0.09] bg-[#141416]/65 px-6 py-16 text-center backdrop-blur animate-fade-up">
            <div className="flex size-14 items-center justify-center rounded-2xl border border-white/[0.08] bg-white/[0.03] text-violet-300">
              <Boxes className="size-6" />
            </div>
            <h2 className="mt-4 text-base font-medium text-white">No 3D worlds yet</h2>
            <p className="mt-1 max-w-sm text-xs leading-relaxed text-white/40">
              Analyze a video in the Lab. When a scene can be reconstructed, it is saved here automatically.
            </p>
            <Link
              href="/lab"
              className="mt-5 rounded-full bg-white px-4 py-2 text-xs font-medium text-[#111214] transition-transform hover:scale-[1.02]"
            >
              Open the Lab
            </Link>
          </div>
        ) : (
          <div className="grid gap-4 lg:grid-cols-[minmax(0,340px)_minmax(0,1fr)]">
            <div className="rounded-[22px] border border-white/[0.07] bg-[#161619]/85 p-3 backdrop-blur animate-fade-up">
              <div className="flex items-center justify-between px-1.5 pb-2">
                <span className="text-[10px] font-medium uppercase tracking-[0.14em] text-white/35">Scenes</span>
                <span className="text-[10px] text-white/30">{worlds.length}</span>
              </div>
              <div className="scrollbar-thin max-h-[calc(100vh-260px)] space-y-1.5 overflow-y-auto pr-0.5">
                {loading && worlds.length === 0 ? (
                  Array.from({ length: 3 }).map((_, index) => <div key={index} className="h-[54px] rounded-xl shimmer" />)
                ) : null}
                {worlds.map((world) => (
                  <div
                    key={world.analysis_id}
                    className={cn(
                      "group flex items-center gap-2 rounded-xl border transition-colors",
                      selectedId === world.analysis_id
                        ? "border-violet-400/35 bg-violet-400/[0.08]"
                        : "border-white/[0.05] bg-white/[0.02] hover:border-white/[0.12]",
                    )}
                  >
                    <button
                      type="button"
                      onClick={() => void loadRecord(world.analysis_id)}
                      className="min-w-0 flex-1 px-3 py-2 text-left"
                    >
                      <div className="truncate text-[11.5px] font-medium text-white/85">{world.analysis_id}</div>
                      <div className="mt-0.5 text-[10px] text-white/35">
                        Revision {world.current_revision ?? 1} · {formatTime(world.updated_at)}
                      </div>
                    </button>
                    <button
                      type="button"
                      onClick={() => void remove(world.analysis_id)}
                      className="mr-2 rounded-lg p-1.5 text-white/20 opacity-0 transition-all hover:bg-rose-500/10 hover:text-rose-300 group-hover:opacity-100"
                      aria-label="Delete world"
                    >
                      <Trash2 className="size-3.5" />
                    </button>
                  </div>
                ))}
              </div>
            </div>

            <div className="rounded-[22px] border border-white/[0.07] bg-[#161619]/85 p-5 backdrop-blur animate-fade-up stagger-2">
              {recordLoading && !record ? (
                <div className="flex items-center gap-2 text-xs text-white/40">
                  <Loader2 className="size-4 animate-spin" /> Loading scene…
                </div>
              ) : record ? (
                <>
                  <div className="flex items-center gap-2.5">
                    <div className="flex size-9 items-center justify-center rounded-xl border border-white/[0.08] bg-white/[0.03] text-violet-300">
                      <Boxes className="size-4" />
                    </div>
                    <div>
                      <h2 className="text-[14px] font-medium text-white/90">{record.analysis_id}</h2>
                      <p className="text-[10px] text-white/35">
                        Revision {record.revision} · {record.reason?.replace(/_/g, " ") || "saved scene"}
                      </p>
                    </div>
                  </div>
                  <div className="mt-4 grid grid-cols-2 gap-2 sm:grid-cols-3">
                    <div className="rounded-xl border border-white/[0.06] bg-white/[0.025] px-3 py-2.5">
                      <div className="text-[9.5px] uppercase tracking-wide text-white/35">Created</div>
                      <div className="mt-0.5 text-[12px] text-white/80">
                        {new Date(record.created_at * 1000).toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" })}
                      </div>
                    </div>
                    <div className="rounded-xl border border-white/[0.06] bg-white/[0.025] px-3 py-2.5">
                      <div className="text-[9.5px] uppercase tracking-wide text-white/35">Source</div>
                      <div className="mt-0.5 truncate text-[12px] text-white/80">{record.source ? String(record.source) : record.analysis_id}</div>
                    </div>
                    <div className="rounded-xl border border-white/[0.06] bg-white/[0.025] px-3 py-2.5">
                      <div className="text-[9.5px] uppercase tracking-wide text-white/35">Changes</div>
                      <div className="mt-0.5 text-[12px] text-white/80">{record.changes?.length ?? 0} recorded</div>
                    </div>
                  </div>
                  <details className="mt-4 text-[10px] text-white/35">
                    <summary className="cursor-pointer select-none hover:text-white/60">Raw scene data</summary>
                    <pre className="scrollbar-thin mt-2 max-h-64 overflow-auto rounded-xl border border-white/[0.06] bg-black/30 p-3 font-mono text-[10px] leading-relaxed">
                      {JSON.stringify({ metadata: record.metadata, result_keys: Object.keys(record.result ?? {}) }, null, 2)}
                    </pre>
                  </details>
                </>
              ) : (
                <div className="flex min-h-[220px] flex-col items-center justify-center text-center">
                  <Boxes className="size-7 text-white/20" />
                  <p className="mt-3 text-xs text-white/35">Pick a scene to see its details.</p>
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
