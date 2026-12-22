"use client";

import * as React from "react";
import { FileUp, Loader2, Play, RefreshCw, Table2 } from "lucide-react";
import { api } from "@/lib/api";
import { ANALYSIS_BOUNCE_CSV } from "@/lib/samples";
import type { AnalysisResponse, Measurement } from "@/lib/types";
import { PageOcean } from "@/components/page-ocean";
import { cn } from "@/lib/utils";

function metricValue(measurement: Measurement): string {
  const raw = Array.isArray(measurement.value) ? measurement.value[0] : null;
  if (typeof raw !== "number" || !Number.isFinite(raw)) return "—";
  const magnitude = Math.abs(raw);
  return magnitude >= 100 || magnitude === 0 ? raw.toFixed(1) : raw.toFixed(3);
}

export default function AnalysisPage() {
  const [csv, setCsv] = React.useState(ANALYSIS_BOUNCE_CSV);
  const [loading, setLoading] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);
  const [response, setResponse] = React.useState<AnalysisResponse | null>(null);
  const [ranId, setRanId] = React.useState("");
  const fileRef = React.useRef<HTMLInputElement>(null);

  const run = async () => {
    if (!csv.trim()) {
      setError("Add some CSV data first.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const result = await api<AnalysisResponse>("/v1/analyses", {
        method: "POST",
        body: {
          analysis_id: `table-${Date.now().toString(36)}`,
          input: { type: "csv", csv_text: csv },
          persist_world: false,
          confidence_level: 0.95,
          acceleration_significance: 0.05,
        },
      });
      setResponse(result);
      setRanId(result.analysis_id);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setLoading(false);
    }
  };

  const measurements = response?.result?.world_model?.measurements ?? [];
  const numeric = measurements.filter((item) => {
    const raw = Array.isArray(item.value) ? item.value[0] : null;
    return typeof raw === "number" && Number.isFinite(raw);
  });

  return (
    <div className="relative min-h-[calc(100vh-96px)] pb-2">
      <PageOcean opacity={0.46} />
      <div className="relative z-10 mx-auto w-full max-w-6xl">
        <div className="mb-5 flex flex-wrap items-end justify-between gap-3 animate-fade-up">
          <div>
            <h1 className="text-2xl font-semibold tracking-tight text-white">Analyze a table</h1>
            <p className="mt-1 text-xs text-white/45">
              Paste a small CSV of measurements and get velocity, acceleration and fits — one click.
            </p>
          </div>
          <button
            type="button"
            onClick={() => {
              setCsv(ANALYSIS_BOUNCE_CSV);
              setResponse(null);
              setError(null);
            }}
            className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.08] bg-white/[0.03] px-3 py-1.5 text-[11px] text-white/55 transition-colors hover:text-white"
          >
            <RefreshCw className="size-3.5" /> Reset sample
          </button>
        </div>

        <div className="grid gap-4 lg:grid-cols-2">
          <div className="rounded-[22px] border border-white/[0.07] bg-[#161619]/88 p-4 backdrop-blur animate-fade-up">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-[12px] font-medium text-white/85">
                <Table2 className="size-4 text-white/70" /> Your data
              </div>
              <div className="flex items-center gap-2">
                <input
                  ref={fileRef}
                  type="file"
                  accept=".csv,text/csv"
                  className="hidden"
                  onChange={(event) => {
                    const file = event.target.files?.[0];
                    if (!file) return;
                    void file.text().then((text) => {
                      setCsv(text);
                      setResponse(null);
                    });
                    event.target.value = "";
                  }}
                />
                <button
                  type="button"
                  onClick={() => fileRef.current?.click()}
                  className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.08] px-2.5 py-1 text-[10.5px] text-white/55 hover:text-white"
                >
                  <FileUp className="size-3" /> Load CSV
                </button>
              </div>
            </div>
            <textarea
              value={csv}
              onChange={(event) => setCsv(event.target.value)}
              spellCheck={false}
              className="scrollbar-thin mt-3 h-[280px] w-full resize-none rounded-xl border border-white/[0.07] bg-black/30 p-3 font-mono text-[10.5px] leading-relaxed text-white/65 outline-none focus:border-white/30"
            />
            {error ? (
              <div className="mt-3 rounded-xl border border-rose-400/25 bg-rose-400/10 px-3 py-2 text-[11px] text-rose-200">{error}</div>
            ) : null}
            <button
              type="button"
              onClick={() => void run()}
              disabled={loading}
              className="mt-3 inline-flex w-full items-center justify-center gap-2 rounded-xl bg-white px-4 py-2.5 text-[12px] font-medium text-[#0c1424] transition-colors hover:bg-white/90 disabled:opacity-50"
            >
              {loading ? <Loader2 className="size-4 animate-spin" /> : <Play className="size-4" />}
              {loading ? "Analyzing…" : "Analyze data"}
            </button>
          </div>

          <div className="rounded-[22px] border border-white/[0.07] bg-[#161619]/88 p-4 backdrop-blur animate-fade-up stagger-2">
            <div className="text-[12px] font-medium text-white/85">Result</div>
            {response ? (
              <>
                <p className="mt-1 text-[10.5px] text-white/35">
                  {numeric.length} measurements · {ranId}
                </p>
                <div className="scrollbar-thin mt-3 grid max-h-[280px] grid-cols-2 gap-2 overflow-y-auto pr-0.5">
                  {numeric.slice(0, 8).map((item) => (
                    <div key={item.id} className="rounded-xl border border-white/[0.06] bg-white/[0.025] px-3 py-2.5">
                      <div className="truncate text-[9.5px] uppercase tracking-wide text-white/35">
                        {item.quantity.replace(/_/g, " ")}
                      </div>
                      <div className="mt-0.5 truncate text-[16px] font-semibold tabular-nums text-white/90">
                        {metricValue(item)}
                        <span className="ml-1 text-[9.5px] font-normal text-white/35">{item.unit || ""}</span>
                      </div>
                    </div>
                  ))}
                  {numeric.length === 0 ? (
                    <div className="col-span-full rounded-xl border border-dashed border-white/[0.07] px-3 py-6 text-center text-[11px] text-white/35">
                      Analysis finished, but no numeric measurements were produced.
                    </div>
                  ) : null}
                </div>
                <details className="mt-3 text-[10px] text-white/35">
                  <summary className="cursor-pointer select-none hover:text-white/60">Raw result</summary>
                  <pre className="scrollbar-thin mt-2 max-h-48 overflow-auto rounded-xl border border-white/[0.06] bg-black/30 p-3 font-mono text-[9.5px] leading-relaxed">
                    {JSON.stringify(response.result, null, 2)}
                  </pre>
                </details>
              </>
            ) : (
              <div className="flex min-h-[300px] flex-col items-center justify-center text-center">
                <Table2 className="size-7 text-white/15" />
                <p className="mt-3 max-w-[230px] text-[11px] leading-relaxed text-white/35">
                  Sample bouncing-ball data is loaded. Press{" "}
                  <span className="text-white/60">Analyze data</span> to see results.
                </p>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
