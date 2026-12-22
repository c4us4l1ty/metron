"use client";

import * as React from "react";
import { Activity, CheckCircle2, Cpu, Database, HardDrive, RefreshCw, XCircle } from "lucide-react";
import { api } from "@/lib/api";
import type { HealthResponse, ReadyResponse, SavedAnalysisSummary } from "@/lib/types";
import { PageOcean } from "@/components/page-ocean";
import { cn } from "@/lib/utils";

export default function StatusPage() {
  const [health, setHealth] = React.useState<HealthResponse | null>(null);
  const [ready, setReady] = React.useState<ReadyResponse | null>(null);
  const [analyses, setAnalyses] = React.useState<SavedAnalysisSummary[]>([]);
  const [domains, setDomains] = React.useState<number>(0);
  const [loading, setLoading] = React.useState(true);
  const [refreshing, setRefreshing] = React.useState(0);

  React.useEffect(() => {
    let cancelled = false;
    async function load() {
      setLoading(true);
      const [healthRes, readyRes, analysesRes, domainsRes] = await Promise.all([
        api<HealthResponse>("/health").catch(() => null),
        api<ReadyResponse>("/readyz").catch(() => null),
        api<{ analyses: SavedAnalysisSummary[] }>("/v1/lab/analyses", { query: { limit: 1 } }).catch(() => ({ analyses: [] })),
        api<{ domains: Array<unknown> }>("/v1/domains").catch(() => ({ domains: [] })),
      ]);
      if (cancelled) return;
      setHealth(healthRes);
      setReady(readyRes);
      setAnalyses(analysesRes.analyses ?? []);
      setDomains(domainsRes.domains?.length ?? 0);
      setLoading(false);
    }
    void load();
    return () => {
      cancelled = true;
    };
  }, [refreshing]);

  const online = Boolean(health) && ready?.status === "ready";

  return (
    <div className="relative min-h-[calc(100vh-96px)] pb-2">
      <PageOcean opacity={0.54} />
      <div className="relative z-10 mx-auto w-full max-w-5xl">
        <div className="mb-6 flex flex-wrap items-end justify-between gap-3 animate-fade-up">
          <div>
            <h1 className="text-2xl font-semibold tracking-tight text-white">System status</h1>
            <p className="mt-1 text-xs text-white/45">Is Metron ready to use right now?</p>
          </div>
          <button
            type="button"
            onClick={() => setRefreshing((value) => value + 1)}
            className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.08] bg-white/[0.03] px-3 py-1.5 text-[11px] text-white/55 transition-colors hover:text-white"
          >
            <RefreshCw className={cn("size-3.5", loading && "animate-spin")} /> Refresh
          </button>
        </div>

        <div
          className={cn(
            "flex items-center gap-4 rounded-[24px] border p-5 backdrop-blur animate-fade-up",
            online
              ? "border-emerald-400/25 bg-emerald-400/[0.06]"
              : "border-rose-400/25 bg-rose-400/[0.06]",
          )}
        >
          <div
            className={cn(
              "flex size-12 items-center justify-center rounded-2xl border",
              online ? "border-emerald-400/25 bg-emerald-400/10 text-emerald-300" : "border-rose-400/25 bg-rose-400/10 text-rose-300",
            )}
          >
            {online ? <CheckCircle2 className="size-6" /> : <XCircle className="size-6" />}
          </div>
          <div>
            <h2 className="text-[16px] font-medium text-white">
              {loading ? "Checking…" : online ? "Everything is online" : "Engine is not reachable"}
            </h2>
            <p className="mt-0.5 text-[12px] text-white/45">
              {online
                ? "Video analysis, graphs and saved history are ready."
                : "Start the API server and refresh this page."}
            </p>
          </div>
        </div>

        <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {[
            { icon: Cpu, label: "Compute engine", value: health?.kernel_backend ?? "—", hint: health?.version ? `v${health.version}` : "—" },
            { icon: Activity, label: "Science modules", value: domains ? `${domains} ready` : "—", hint: "Chemistry to neuroscience" },
            { icon: Database, label: "Saved analyses", value: analyses.length > 0 ? "Working" : "Ready", hint: "Reopen without recomputing" },
            { icon: HardDrive, label: "Storage", value: ready?.status === "ready" ? "Writable" : "—", hint: health?.data_directory ? "Local data folder" : "—" },
          ].map((item, index) => {
            const Icon = item.icon;
            return (
              <div
                key={item.label}
                className={`rounded-[20px] border border-white/[0.07] bg-[#18181b]/85 p-4 backdrop-blur animate-fade-up stagger-${index + 1}`}
              >
                <div className="flex size-8 items-center justify-center rounded-xl border border-white/[0.08] bg-white/[0.03] text-white/70">
                  <Icon className="size-4" />
                </div>
                <div className="mt-3 text-[10px] uppercase tracking-wide text-white/35">{item.label}</div>
                <div className="mt-0.5 truncate text-[14px] font-medium text-white/85">{item.value}</div>
                <div className="mt-0.5 truncate text-[10px] text-white/30">{item.hint}</div>
              </div>
            );
          })}
        </div>

        {health ? (
          <details className="mt-4 rounded-[18px] border border-white/[0.06] bg-white/[0.02] px-4 py-3 text-[11px] text-white/40">
            <summary className="cursor-pointer select-none hover:text-white/65">Technical details</summary>
            <pre className="mt-2 overflow-x-auto font-mono text-[10px] leading-relaxed">
              {JSON.stringify({ health, ready }, null, 2)}
            </pre>
          </details>
        ) : null}
      </div>
    </div>
  );
}
