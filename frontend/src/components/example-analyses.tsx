"use client";

import * as React from "react";
import { createPortal } from "react-dom";
import { X } from "lucide-react";
import EXAMPLES from "@/lib/example-analyses.json";
import { cn, formatNumber } from "@/lib/utils";

/**
 * Worked-example analyses: real published datasets, computed once offline
 * through the same `analyze_domain` code path the API serves, shipped as
 * static records. Clicking a record never triggers a live calculation — it
 * opens the recorded analysis with the published truth beside every number.
 *
 * Visual language is deliberately that of a lab instrument: hairline plot
 * frames with real axes, monospace readouts, provenance in the header —
 * no decorative chips or marketing gradients.
 */

interface Truth {
  value?: number;
  min?: number;
  max?: number;
  unit?: string;
  label: string;
}

interface ExampleMeasurement {
  id: string;
  label: string;
  value: number | null;
  uncertainty: number | null;
  unit: string;
  method: string;
  truth: Truth | null;
}

interface ExampleCase {
  id: string;
  kind: string;
  kindLabel: string;
  domain: string;
  operation: string;
  title: string;
  source: string;
  truthSummary: string;
  /** True observation count in the source dataset (charts may show fewer, binned points). */
  sampleCount: number;
  series: { x: number[]; y: number[]; xLabel: string; yLabel: string };
  peaks: Array<{ position: number; height: number }>;
  fittedFwhm: number | null;
  measurements: ExampleMeasurement[];
  limitations: string[];
}

const CASES = EXAMPLES as unknown as ExampleCase[];

/** Data-line colour per kind — used only for the line and a 6px marker. */
const KIND_COLOR: Record<string, string> = {
  spectrum: "#f59e0b",
  growth: "#34d399",
  lightcurve: "#a78bfa",
  sensor: "#38bdf8",
};

/** "peak-1-center" → "Peak 1 Center" for readouts; prose labels pass through. */
function prettyLabel(label: string): string {
  if (!/^[a-z0-9]+(-[a-z0-9]+)+$/.test(label)) return label;
  return label
    .split("-")
    .map((word) => (word.length <= 2 ? word.toUpperCase() : word.charAt(0).toUpperCase() + word.slice(1)))
    .join(" ");
}

/** The measurement each record headlines (the one carrying the truth). */
const HEADLINE: Record<string, string> = {
  "blue-led-spectrum": "peak-1-center",
  "chick-growth": "growth-rate",
  "mauna-loa-co2": "trend-slope",
  "sunspots-lightcurve": "periodicity-period",
};

function fmt(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  const magnitude = Math.abs(value);
  if (magnitude !== 0 && (magnitude >= 1e5 || magnitude < 1e-3)) return value.toExponential(2);
  return formatNumber(value, magnitude >= 100 ? 1 : magnitude >= 1 ? 4 : 5);
}

/** Uncertainties and deltas read as ±0.13, not ±0.13299 — 2 significant figures. */
function fmtSigma(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value) || value === 0) return "0";
  return Number(value.toPrecision(2)).toString();
}

function agreement(measurement: ExampleMeasurement): { text: string; tone: string } | null {
  const truth = measurement.truth;
  if (!truth || measurement.value === null) return null;
  if (truth.value !== undefined && truth.value !== 0) {
    const delta = measurement.value - truth.value;
    const pct = Math.abs(delta / truth.value) * 100;
    const sign = delta >= 0 ? "+" : "−";
    const text = `${sign}${fmtSigma(Math.abs(delta))} ${measurement.unit} · ${pct < 1 ? pct.toFixed(2) : pct.toFixed(1)}%`;
    return { text, tone: pct <= 5 ? "text-emerald-300/75" : pct <= 15 ? "text-amber-300/75" : "text-white/50" };
  }
  if (truth.min !== undefined && truth.max !== undefined) {
    const inside = measurement.value >= truth.min && measurement.value <= truth.max;
    return {
      text: inside ? `within ${fmt(truth.min)}–${fmt(truth.max)} ✓` : `outside ${fmt(truth.min)}–${fmt(truth.max)}`,
      tone: inside ? "text-emerald-300/75" : "text-amber-300/75",
    };
  }
  return null;
}

function truthCell(measurement: ExampleMeasurement): string {
  const truth = measurement.truth;
  if (!truth) return "—";
  if (truth.value !== undefined) return `${fmt(truth.value)} ${truth.unit ?? measurement.unit}`.trim();
  if (truth.min !== undefined && truth.max !== undefined) {
    return `${fmt(truth.min)}–${fmt(truth.max)} ${truth.unit ?? measurement.unit}`.trim();
  }
  return "—";
}

function extent(values: number[]): [number, number] {
  let min = Infinity;
  let max = -Infinity;
  for (const value of values) {
    if (value < min) min = value;
    if (value > max) max = value;
  }
  if (min === max) {
    min -= 1;
    max += 1;
  }
  return [min, max];
}

/** Mini plot with a real frame, axis lines and tick labels — a figure, not a blob. */
function MiniPlot({ example }: { example: ExampleCase }) {
  const { x, y } = example.series;
  if (x.length < 2) return null;
  const color = KIND_COLOR[example.kind] ?? KIND_COLOR.sensor;
  const width = 268;
  const height = 78;
  const pad = { l: 34, r: 6, t: 6, b: 16 };
  const [xMin, xMax] = extent(x);
  const [yMin, yMax] = extent(y);
  const sx = (value: number) => pad.l + ((value - xMin) / (xMax - xMin)) * (width - pad.l - pad.r);
  const sy = (value: number) => height - pad.b - ((value - yMin) / (yMax - yMin)) * (height - pad.t - pad.b);
  const points = x.map((value, index) => `${sx(value).toFixed(1)},${sy(y[index]).toFixed(1)}`).join(" ");
  const yTicks = [yMin, (yMin + yMax) / 2, yMax];
  const xTicks = [xMin, xMax];
  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="w-full"
      role="img"
      aria-label={`${example.title}: ${example.series.yLabel} against ${example.series.xLabel}`}
    >
      <rect x={0} y={0} width={width} height={height} fill="#0b0b0d" />
      {/* horizontal gridlines + y tick labels */}
      {yTicks.map((tick, index) => (
        <g key={`y-${index}`}>
          <line
            x1={pad.l}
            x2={width - pad.r}
            y1={sy(tick)}
            y2={sy(tick)}
            stroke="rgba(255,255,255,0.055)"
            strokeDasharray={index === 0 ? undefined : "2 3"}
          />
          <text x={pad.l - 4} y={sy(tick) + 3} textAnchor="end" fontSize="7" fill="rgba(255,255,255,0.38)" fontFamily="ui-monospace, monospace">
            {fmt(tick)}
          </text>
        </g>
      ))}
      {/* axis frame */}
      <line x1={pad.l} x2={pad.l} y1={pad.t} y2={height - pad.b} stroke="rgba(255,255,255,0.18)" />
      <line x1={pad.l} x2={width - pad.r} y1={height - pad.b} y2={height - pad.b} stroke="rgba(255,255,255,0.18)" />
      {xTicks.map((tick, index) => (
        <text
          key={`x-${index}`}
          x={sx(tick)}
          y={height - 5}
          textAnchor={index === 0 ? "start" : "end"}
          fontSize="7"
          fill="rgba(255,255,255,0.38)"
          fontFamily="ui-monospace, monospace"
        >
          {fmt(tick)}
        </text>
      ))}
      <polyline points={points} fill="none" stroke={color} strokeWidth="1.25" />
    </svg>
  );
}

function BigChart({ example }: { example: ExampleCase }) {
  const { x, y, xLabel, yLabel } = example.series;
  const color = KIND_COLOR[example.kind] ?? KIND_COLOR.sensor;
  const width = 720;
  const height = 240;
  const pad = { l: 56, r: 16, t: 16, b: 36 };
  const [xMin, xMax] = extent(x);
  const [yMin, yMax] = extent(y);
  const sx = (value: number) => pad.l + ((value - xMin) / (xMax - xMin)) * (width - pad.l - pad.r);
  const sy = (value: number) => height - pad.b - ((value - yMin) / (yMax - yMin)) * (height - pad.t - pad.b);
  const points = x.map((value, index) => `${sx(value).toFixed(1)},${sy(y[index]).toFixed(1)}`).join(" ");
  const yTicks = [yMin, yMin + (yMax - yMin) / 2, yMax];
  const xTicks = [xMin, xMin + (xMax - xMin) / 2, xMax];
  const peak = example.peaks[0];
  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="w-full" role="img" aria-label={`${example.title} chart`}>
      <rect x={0} y={0} width={width} height={height} fill="#0b0b0d" />
      {yTicks.map((tick, index) => (
        <g key={`y-${index}`}>
          <line x1={pad.l} x2={width - pad.r} y1={sy(tick)} y2={sy(tick)} stroke="rgba(255,255,255,0.06)" />
          <text x={pad.l - 8} y={sy(tick) + 3.5} textAnchor="end" fontSize="9.5" fill="rgba(255,255,255,0.42)" fontFamily="ui-monospace, monospace">
            {fmt(tick)}
          </text>
        </g>
      ))}
      <line x1={pad.l} x2={pad.l} y1={pad.t} y2={height - pad.b} stroke="rgba(255,255,255,0.22)" />
      <line x1={pad.l} x2={width - pad.r} y1={height - pad.b} y2={height - pad.b} stroke="rgba(255,255,255,0.22)" />
      {xTicks.map((tick, index) => (
        <text key={`x-${index}`} x={sx(tick)} y={height - 12} textAnchor="middle" fontSize="9.5" fill="rgba(255,255,255,0.42)" fontFamily="ui-monospace, monospace">
          {fmt(tick)}
        </text>
      ))}
      {peak ? (
        <g>
          <line
            x1={sx(peak.position)}
            x2={sx(peak.position)}
            y1={pad.t}
            y2={height - pad.b}
            stroke="rgba(251,191,36,0.5)"
            strokeDasharray="4 4"
          />
          <text x={sx(peak.position) + 6} y={pad.t + 12} fontSize="10" fill="rgba(251,191,36,0.85)" fontFamily="ui-monospace, monospace">
            peak {peak.position.toFixed(1)}
          </text>
        </g>
      ) : null}
      <polyline points={points} fill="none" stroke={color} strokeWidth="1.5" />
      <text x={width / 2} y={height - 3} textAnchor="middle" fontSize="9.5" fill="rgba(255,255,255,0.38)">
        {xLabel}
      </text>
      <text
        x={13}
        y={height / 2}
        textAnchor="middle"
        fontSize="9.5"
        fill="rgba(255,255,255,0.38)"
        transform={`rotate(-90 13 ${height / 2})`}
      >
        {yLabel}
      </text>
    </svg>
  );
}

function ExampleDetail({ example, onClose }: { example: ExampleCase; onClose: () => void }) {
  React.useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      window.removeEventListener("keydown", onKey);
      document.body.style.overflow = previousOverflow;
    };
  }, [onClose]);

  const color = KIND_COLOR[example.kind] ?? KIND_COLOR.sensor;

  return createPortal(
    <div
      className="fixed inset-0 z-[120] flex items-start justify-center overflow-y-auto bg-black/75 px-4 py-6 backdrop-blur-sm"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
      role="presentation"
    >
      <div
        className="w-[min(880px,96vw)] overflow-hidden rounded-2xl border border-white/[0.09] bg-[#121215] shadow-[0_50px_140px_-50px_rgba(0,0,0,0.95)]"
        role="dialog"
        aria-modal="true"
        aria-label={example.title}
      >
        <div className="flex items-start justify-between gap-4 border-b border-white/[0.07] px-6 py-4">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2 font-mono text-[9.5px] uppercase tracking-wider text-white/40">
              <span className="inline-block size-1.5 rounded-[2px]" style={{ background: color }} />
              <span>{example.kindLabel}</span>
              <span className="text-white/25">·</span>
              <span>{example.domain} / {example.operation}</span>
              <span className="text-white/25">·</span>
              <span className="text-white/30">static record</span>
            </div>
            <h2 className="mt-1.5 text-[16px] font-semibold tracking-tight text-white">{example.title}</h2>
            <p className="mt-0.5 text-[11px] leading-relaxed text-white/45">{example.source}</p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="flex size-8 shrink-0 items-center justify-center rounded-lg border border-white/[0.08] text-white/50 transition-colors hover:border-white/25 hover:text-white"
            aria-label="Close example"
          >
            <X className="size-4" />
          </button>
        </div>

        <div className="space-y-4 px-6 py-5">
          <div className="flex items-start gap-2.5 rounded-lg border border-emerald-400/20 bg-emerald-400/[0.05] px-3.5 py-2.5">
            <span className="mt-[3px] inline-block size-1.5 shrink-0 rounded-full bg-emerald-400/80" />
            <p className="text-[11px] leading-relaxed text-emerald-100/80">
              <span className="font-mono text-[9.5px] uppercase tracking-wider text-emerald-300/85">ground truth · </span>
              {example.truthSummary}
            </p>
          </div>

          <div className="overflow-hidden rounded-lg border border-white/[0.07]">
            <BigChart example={example} />
          </div>

          <div className="overflow-x-auto rounded-lg border border-white/[0.06] bg-[#0e0e11]">
            <table className="w-full min-w-[560px] text-left text-[11px]">
              <thead className="border-b border-white/[0.06] font-mono text-[9px] uppercase tracking-wider text-white/35">
                <tr>
                  <th className="px-3 py-2 font-medium">Measurement</th>
                  <th className="px-3 py-2 font-medium">Metron ± σ</th>
                  <th className="px-3 py-2 font-medium">Reference truth</th>
                  <th className="px-3 py-2 font-medium">Agreement</th>
                </tr>
              </thead>
              <tbody>
                {example.measurements
                  .filter((measurement) => measurement.value !== null)
                  .map((measurement) => {
                    const agree = agreement(measurement);
                    return (
                      <tr key={measurement.id} className="border-b border-white/[0.04] last:border-0">
                        <td className="px-3 py-2">
                          <span className="text-white/85">{prettyLabel(measurement.label)}</span>
                          <span className="mt-0.5 block font-mono text-[9px] text-white/30">{measurement.method}</span>
                        </td>
                        <td className="px-3 py-2 font-mono tabular-nums text-white/90">
                          {fmt(measurement.value)}
                          {measurement.uncertainty !== null ? (
                            <span className="text-white/45"> ± {fmtSigma(measurement.uncertainty)}</span>
                          ) : null}
                          <span className="ml-1 text-[9.5px] text-white/35">{measurement.unit}</span>
                        </td>
                        <td className="px-3 py-2">
                          <span className="font-mono text-white/70">{truthCell(measurement)}</span>
                          {measurement.truth ? (
                            <span className="mt-0.5 block text-[9px] text-white/35">{measurement.truth.label}</span>
                          ) : null}
                        </td>
                        <td className={cn("px-3 py-2 font-mono text-[10.5px]", agree?.tone ?? "text-white/30")}>
                          {agree?.text ?? "—"}
                        </td>
                      </tr>
                    );
                  })}
              </tbody>
            </table>
          </div>

          {example.limitations.length > 0 ? (
            <div className="text-[10px] leading-relaxed text-white/35">
              <span className="font-mono text-[9px] uppercase tracking-wider text-white/30">limitations · </span>
              {example.limitations.join(" · ")}
            </div>
          ) : null}

          <p className="font-mono text-[9px] text-white/28">
            static record — computed once offline through the same analysis code path as the live console
          </p>
        </div>
      </div>
    </div>,
    document.body,
  );
}

export function ExampleAnalyses() {
  const [openId, setOpenId] = React.useState<string | null>(null);
  const open = CASES.find((example) => example.id === openId) ?? null;

  return (
    <div className="w-full max-w-2xl">
      <div className="mb-3 flex items-baseline gap-3">
        <h2 className="font-mono text-[10px] uppercase tracking-[0.14em] text-white/45">Worked examples</h2>
        <span className="h-px flex-1 bg-white/[0.08]" />
        <span className="font-mono text-[9.5px] text-white/30">{CASES.length} records · click to inspect</span>
      </div>

      <div className="grid gap-2.5 sm:grid-cols-2">
        {CASES.map((example) => {
          const color = KIND_COLOR[example.kind] ?? KIND_COLOR.sensor;
          const headlineId = HEADLINE[example.id];
          const headline =
            example.measurements.find((measurement) => measurement.id === headlineId) ??
            example.measurements.find((measurement) => measurement.truth) ??
            example.measurements[0];
          const agree = headline ? agreement(headline) : null;
          const n = example.sampleCount;
          return (
            <button
              key={example.id}
              type="button"
              onClick={() => setOpenId(example.id)}
              className="group rounded-xl border border-white/[0.07] bg-[#111114] p-3 text-left transition-colors hover:border-white/[0.17]"
            >
              <div className="flex items-center justify-between gap-2 font-mono text-[9px] uppercase tracking-wider">
                <span className="flex items-center gap-1.5 text-white/55">
                  <span className="inline-block size-1.5 rounded-[2px]" style={{ background: color }} />
                  {example.kindLabel}
                </span>
                <span className="text-white/28">{example.domain} · n={n}</span>
              </div>
              <div className="mt-1.5 text-[12.5px] font-medium leading-snug text-white/90">{example.title}</div>

              <div className="mt-2 overflow-hidden rounded-md border border-white/[0.06]">
                <MiniPlot example={example} />
              </div>

              {headline && headline.value !== null ? (
                <div className="mt-2.5 space-y-1">
                  <div className="flex items-baseline justify-between gap-2">
                    <span className="truncate text-[10px] text-white/45">{prettyLabel(headline.label)}</span>
                    <span className="shrink-0 font-mono text-[13.5px] tabular-nums text-white">
                      {fmt(headline.value)}
                      {headline.uncertainty !== null ? (
                        <span className="text-[10.5px] text-white/45"> ± {fmtSigma(headline.uncertainty)}</span>
                      ) : null}
                      <span className="ml-1 text-[9.5px] text-white/40">{headline.unit}</span>
                    </span>
                  </div>
                  {headline.truth ? (
                    <div className="flex items-baseline justify-between gap-2 font-mono text-[9.5px]">
                      <span className="truncate text-white/40">
                        ref {truthCell(headline)} <span className="text-white/28">· {headline.truth.label}</span>
                      </span>
                      {agree ? <span className={cn("shrink-0", agree.tone)}>{agree.text}</span> : null}
                    </div>
                  ) : null}
                </div>
              ) : null}

              <div className="mt-2 font-mono text-[9px] uppercase tracking-wider text-white/28 transition-colors group-hover:text-white/55">
                open record →
              </div>
            </button>
          );
        })}
      </div>

      {open ? <ExampleDetail example={open} onClose={() => setOpenId(null)} /> : null}
    </div>
  );
}
