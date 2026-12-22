"use client";

import * as React from "react";
import { CheckCircle2, GitCompareArrows, Loader2, Play, Sigma, SlidersHorizontal, Wrench } from "lucide-react";
import { api } from "@/lib/api";
import { SAMPLE_ENVELOPE, TOOL_SAMPLES } from "@/lib/samples";
import { PageOcean } from "@/components/page-ocean";
import { cn } from "@/lib/utils";

type ToolId = "compare" | "uncertainty" | "plan";

const TOOLS: Array<{
  id: ToolId;
  title: string;
  text: string;
  icon: React.ComponentType<{ className?: string }>;
  tint: string;
  glow: string;
}> = [
  {
    id: "compare",
    title: "Compare models",
    text: "Which formula fits the data best? Returns the winner and fit scores.",
    icon: GitCompareArrows,
    tint: "text-sky-300",
    glow: "from-sky-400/15",
  },
  {
    id: "uncertainty",
    title: "Uncertainty check",
    text: "How much could calibration and timing errors move the answer?",
    icon: Sigma,
    tint: "text-amber-300",
    glow: "from-amber-400/15",
  },
  {
    id: "plan",
    title: "Plan an experiment",
    text: "Pick the next measurement points that teach you the most.",
    icon: SlidersHorizontal,
    tint: "text-emerald-300",
    glow: "from-emerald-400/15",
  },
];

function runTool(id: ToolId): Promise<Record<string, unknown>> {
  if (id === "compare") {
    return api<Record<string, unknown>>("/v1/models/compare", {
      method: "POST",
      body: { analysis_id: "compare-demo", input: TOOL_SAMPLES.compare.input, parameters: TOOL_SAMPLES.compare.parameters },
    });
  }
  if (id === "uncertainty") {
    return api<Record<string, unknown>>("/v1/uncertainties/propagate", {
      method: "POST",
      body: { result: SAMPLE_ENVELOPE, uncertainty: TOOL_SAMPLES.uncertainty.uncertainty },
    });
  }
  return api<Record<string, unknown>>("/v1/experiments/plan", {
    method: "POST",
    body: {
      mode: "parameter_estimation",
      existing_x: TOOL_SAMPLES.plan.existing_x,
      model: TOOL_SAMPLES.plan.model,
      budget: TOOL_SAMPLES.plan.budget,
      objective: TOOL_SAMPLES.plan.objective,
      target_parameter: TOOL_SAMPLES.plan.target_parameter,
      noise_sigma: TOOL_SAMPLES.plan.noise_sigma,
      candidate_count: TOOL_SAMPLES.plan.candidate_count,
    },
  });
}

export default function ToolsPage() {
  const [active, setActive] = React.useState<ToolId>("compare");
  const [loading, setLoading] = React.useState<ToolId | null>(null);
  const [result, setResult] = React.useState<{ id: ToolId; data: Record<string, unknown> } | null>(null);
  const [error, setError] = React.useState<string | null>(null);

  const execute = async (id: ToolId) => {
    setActive(id);
    setLoading(id);
    setError(null);
    try {
      const data = await runTool(id);
      setResult({ id, data });
    } catch (caught) {
      setResult(null);
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setLoading(null);
    }
  };

  return (
    <div className="relative min-h-[calc(100vh-96px)] pb-2">
      <PageOcean opacity={0.46} />
      <div className="relative z-10 mx-auto w-full max-w-6xl">
        <div className="mb-5 flex flex-wrap items-end justify-between gap-3 animate-fade-up">
          <div>
            <h1 className="text-2xl font-semibold tracking-tight text-white">Quick tools</h1>
            <p className="mt-1 text-xs text-white/45">Three one-click checks with sample data already loaded.</p>
          </div>
          <span className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.07] bg-white/[0.025] px-3 py-1 text-[10px] text-white/40">
            <Wrench className="size-3" /> No setup
          </span>
        </div>

        <div className="grid gap-3 sm:grid-cols-3">
          {TOOLS.map((tool, index) => {
            const Icon = tool.icon;
            const selected = active === tool.id;
            return (
              <button
                key={tool.id}
                type="button"
                onClick={() => void execute(tool.id)}
                disabled={Boolean(loading)}
                className={cn(
                  "card-lift group relative overflow-hidden rounded-[22px] border p-4 text-left backdrop-blur transition-all disabled:opacity-70 animate-fade-up",
                  `stagger-${index + 1}`,
                  selected
                    ? "border-white/35 bg-[#1b1e25]/90 shadow-[0_0_40px_-24px_rgba(255,255,255,0.3)]"
                    : "border-white/[0.07] bg-[#18181b]/85 hover:border-white/[0.15]",
                )}
              >
                <div className={cn("pointer-events-none absolute inset-0 bg-gradient-to-br to-transparent opacity-50", tool.glow)} />
                <div className="relative flex items-center justify-between">
                  <span className="flex size-9 items-center justify-center rounded-xl border border-white/[0.08] bg-black/30">
                    <Icon className={cn("size-4", tool.tint)} />
                  </span>
                  <span className="inline-flex items-center gap-1 text-[10.5px] font-medium text-white/45 transition-colors group-hover:text-white/80">
                    {loading === tool.id ? <Loader2 className="size-3.5 animate-spin" /> : <Play className="size-3" />}
                    Run
                  </span>
                </div>
                <div className="relative mt-4 text-[13.5px] font-medium text-white/90">{tool.title}</div>
                <p className="relative mt-1 text-[11px] leading-relaxed text-white/40">{tool.text}</p>
              </button>
            );
          })}
        </div>

        {error ? (
          <div className="mt-4 rounded-xl border border-rose-400/25 bg-rose-400/10 px-3 py-2 text-[11px] text-rose-200">{error}</div>
        ) : null}

        <div className="mt-4 rounded-[22px] border border-white/[0.07] bg-[#161619]/88 p-5 backdrop-blur animate-fade-up stagger-2">
          {result ? (
            <>
              <div className="flex items-center gap-2 text-[12px] font-medium text-white/85">
                <CheckCircle2 className="size-4 text-emerald-300" />
                {TOOLS.find((item) => item.id === result.id)?.title} · result
              </div>
              <div className="mt-3 grid gap-2 sm:grid-cols-3">
                {Object.entries(result.data)
                  .filter(([, value]) => typeof value === "string" || typeof value === "number" || typeof value === "boolean")
                  .slice(0, 6)
                  .map(([key, value]) => (
                    <div key={key} className="rounded-xl border border-white/[0.06] bg-white/[0.025] px-3 py-2.5">
                      <div className="truncate text-[9.5px] uppercase tracking-wide text-white/35">{key.replace(/_/g, " ")}</div>
                      <div className="mt-0.5 truncate text-[14px] font-medium text-white/85">{String(value)}</div>
                    </div>
                  ))}
              </div>
              <details className="mt-3 text-[10px] text-white/35" open>
                <summary className="cursor-pointer select-none hover:text-white/60">Full response</summary>
                <pre className="scrollbar-thin mt-2 max-h-[260px] overflow-auto rounded-xl border border-white/[0.06] bg-black/30 p-3 font-mono text-[10px] leading-relaxed">
                  {JSON.stringify(result.data, null, 2)}
                </pre>
              </details>
            </>
          ) : (
            <div className="flex min-h-[180px] flex-col items-center justify-center text-center">
              <Wrench className="size-7 text-white/15" />
              <p className="mt-3 text-[11px] text-white/35">Pick a tool above to run it on sample data.</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
