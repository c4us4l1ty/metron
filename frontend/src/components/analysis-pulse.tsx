"use client";

import * as React from "react";
import { createPortal } from "react-dom";
import { Check, Cpu, Loader2 } from "lucide-react";

/**
 * The analysis overlay shown while a job runs. It exists to make one thing
 * obvious: the numbers come from local, staged computation — decoding,
 * classical trackers, least-squares fits, SI scaling — not from a language
 * model writing prose. Every row names the real stage and, where the job
 * reports them, the live frame counters.
 */

const STAGES: Array<{ match: string[]; title: string; detail: string }> = [
  { match: ["starting"], title: "Decoding frames", detail: "reading the footage locally, frame by frame" },
  { match: ["tracking", "detecting"], title: "Tracking the object", detail: "Norfair · ByteTrack · OC-SORT on CPU" },
  { match: ["measuring_lightcurve", "inferring"], title: "Fitting the physics", detail: "least-squares + residuals, no guessing" },
  { match: ["estimating_context"], title: "Estimating scene scale", detail: "size priors → SI units with σ" },
  { match: ["reconstructing_3d"], title: "Reconstructing 3D", detail: "depth, graphs and splats from pixels" },
];

function stageIndex(progress: Record<string, unknown> | null, fallbackStage: string): number {
  const stage = String(progress?.stage ?? "");
  if (!stage) return fallbackStage.toLowerCase().includes("upload") ? -1 : 0;
  if (stage === "complete" || stage === "failed") return STAGES.length;
  const found = STAGES.findIndex((item) => item.match.includes(stage));
  return found === -1 ? 0 : found;
}

function numberFrom(progress: Record<string, unknown> | null, key: string): number | null {
  const value = progress?.[key];
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

export function AnalysisPulse({
  stageLabel,
  progress,
  elapsed,
}: {
  stageLabel: string;
  progress: Record<string, unknown> | null;
  elapsed: number;
}) {
  const active = stageIndex(progress, stageLabel);
  const processed = numberFrom(progress, "processed_frames");
  const tracked = numberFrom(progress, "tracked_frames");

  // Portal to <body> so the overlay's fixed positioning can never be captured
  // by an ancestor transform/filter inside the lab layout.
  return createPortal(
    <div className="fixed inset-0 z-[110] flex items-center justify-center bg-black/72 px-4 backdrop-blur-[6px]">
      <div className="w-[min(460px,94vw)] overflow-hidden rounded-3xl border border-white/[0.09] bg-[#101013] shadow-[0_40px_120px_-40px_rgba(0,0,0,0.95)]">
        {/* Scanning viewport — frames lighting up under a sweep line. */}
        <div className="relative h-[104px] overflow-hidden border-b border-white/[0.07] bg-[#0a0a0c]">
          <div className="absolute inset-0 metron-framegrid" />
          <div className="absolute inset-y-0 w-24 metron-sweep bg-gradient-to-r from-transparent via-sky-300/[0.16] to-transparent" />
          <svg viewBox="0 0 460 104" className="absolute inset-0 h-full w-full" preserveAspectRatio="none">
            <path
              d="M0 70 L36 70 L48 44 L60 70 L84 70 L96 52 L108 70 L150 70 L162 30 L174 70 L210 70 L224 58 L238 70 L280 70 L292 40 L304 70 L346 70 L358 54 L370 70 L410 70 L424 46 L438 70 L460 70"
              fill="none"
              stroke="rgba(125,211,252,0.85)"
              strokeWidth="1.5"
              className="metron-draw"
            />
          </svg>
          <div className="absolute left-3 top-2.5 flex items-center gap-1.5 rounded-full border border-white/10 bg-black/50 px-2 py-0.5 text-[9px] uppercase tracking-wider text-white/55 backdrop-blur">
            <span className="relative flex size-1.5">
              <span className="absolute inline-flex size-full rounded-full bg-sky-300 animate-ping" />
              <span className="relative inline-flex size-1.5 rounded-full bg-sky-300" />
            </span>
            live · on this machine
          </div>
          {processed !== null || tracked !== null ? (
            <div className="absolute bottom-2.5 right-3 rounded-full border border-white/10 bg-black/50 px-2 py-0.5 font-mono text-[9.5px] tabular-nums text-white/60 backdrop-blur">
              {processed !== null ? `${processed} frames scanned` : ""}
              {processed !== null && tracked !== null ? " · " : ""}
              {tracked !== null ? `${tracked} samples` : ""}
            </div>
          ) : null}
        </div>

        <div className="p-5">
          <div className="flex items-center justify-between gap-3">
            <div className="text-[13.5px] font-medium tracking-tight text-white/90">{stageLabel}</div>
            <div className="font-mono text-[11px] tabular-nums text-white/40">{elapsed.toFixed(1)}s</div>
          </div>

          <ol className="mt-3.5 space-y-2">
            {STAGES.map((stage, index) => {
              const done = index < active;
              const current = index === active;
              return (
                <li key={stage.title} className="flex items-start gap-2.5">
                  <span
                    className={
                      done
                        ? "mt-[1px] flex size-4 shrink-0 items-center justify-center rounded-full border border-emerald-400/40 bg-emerald-400/15 text-emerald-300"
                        : current
                          ? "mt-[1px] flex size-4 shrink-0 items-center justify-center rounded-full border border-sky-400/40 bg-sky-400/15"
                          : "mt-[1px] flex size-4 shrink-0 items-center justify-center rounded-full border border-white/[0.09]"
                    }
                  >
                    {done ? (
                      <Check className="size-2.5" />
                    ) : current ? (
                      <Loader2 className="size-2.5 animate-spin text-sky-300" />
                    ) : null}
                  </span>
                  <span className="min-w-0">
                    <span
                      className={`block text-[11.5px] leading-tight ${
                        done ? "text-white/70" : current ? "text-white/90" : "text-white/32"
                      }`}
                    >
                      {stage.title}
                    </span>
                    <span className={`block text-[9.5px] leading-tight ${current ? "text-white/45" : "text-white/25"}`}>
                      {stage.detail}
                    </span>
                  </span>
                </li>
              );
            })}
          </ol>

          <div className="mt-4 flex items-start gap-2 rounded-xl border border-white/[0.06] bg-white/[0.02] px-3 py-2.5">
            <Cpu className="mt-[1px] size-3.5 shrink-0 text-sky-300/80" />
            <p className="text-[9.5px] leading-relaxed text-white/45">
              Every number is computed here from the footage — trackers, fits, residuals and σ.
              No language model writes the results.
            </p>
          </div>
        </div>
      </div>
    </div>,
    document.body,
  );
}
