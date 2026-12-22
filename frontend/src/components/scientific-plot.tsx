"use client";

import * as React from "react";
import { createPortal } from "react-dom";
import { Download, Info, LineChart as LineChartIcon, Maximize2 } from "lucide-react";
import type { LabGraph } from "@/lib/types";
import { formatNumber } from "@/lib/utils";

const SERIES_COLORS = [
  "#7db4ff",
  "#5eead4",
  "#fbbf24",
  "#fb7185",
  "#c4b5fd",
  "#34d399",
  "#f97316",
  "#38bdf8",
];

interface HoverEntry {
  label: string;
  value: number;
  unit: string;
  color: string;
  px: number;
  py: number;
}

interface HoverPoint {
  svgX: number;
  dataX: number;
  xUnit: string;
  entries: HoverEntry[];
}

function axisValue(value: number): string {
  if (!Number.isFinite(value)) return "—";
  if (value === 0) return "0";
  const magnitude = Math.abs(value);
  if (magnitude >= 10000 || magnitude < 0.001) return value.toExponential(1);
  if (magnitude >= 100) return formatNumber(value, 0);
  if (magnitude >= 10) return formatNumber(value, 1);
  return formatNumber(value, 3);
}

function logTick(value: number, transformed: boolean): string {
  if (!transformed) return axisValue(value);
  const exponent = Math.round(value);
  const linear = 10 ** exponent;
  if (Math.abs(exponent) <= 3) return formatNumber(linear, linear >= 100 ? 0 : linear >= 1 ? 1 : 3);
  return `1e${exponent}`;
}

function labelWithUnit(label: string, unit: string): string {
  if (!unit) return label;
  return `${label} (${unit})`;
}

function downloadText(filename: string, content: string, mime: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

export function ScientificPlot({
  graph,
  height: heightProp = 320,
  onSeek,
}: {
  graph: LabGraph;
  height?: number;
  onSeek?: (x: number) => void;
}) {
  const svgRef = React.useRef<SVGSVGElement>(null);
  const [hover, setHover] = React.useState<HoverPoint | null>(null);
  const [expanded, setExpanded] = React.useState(false);
  const [fullHeight, setFullHeight] = React.useState(640);

  // YouTube-style fullscreen: Esc / backdrop click / Close all exit, and the
  // page behind stops scrolling while the overlay is open.
  React.useEffect(() => {
    if (!expanded) return;
    const measure = () => setFullHeight(Math.max(380, window.innerHeight - 170));
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") setExpanded(false);
    };
    measure();
    window.addEventListener("keydown", onKey);
    window.addEventListener("resize", measure);
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("resize", measure);
      document.body.style.overflow = previousOverflow;
    };
  }, [expanded]);

  const height = expanded ? fullHeight : heightProp;

  const width = 860;
  const pad = { top: 18, right: 22, bottom: 48, left: 68 };
  const plotWidth = width - pad.left - pad.right;
  const plotHeight = height - pad.top - pad.bottom;
  const xLog = graph.x_scale === "log";
  const yLog = graph.y_scale === "log";

  const prepared = React.useMemo(() => {
    return graph.series
      .map((series, index) => ({
        ...series,
        color: SERIES_COLORS[index % SERIES_COLORS.length],
        points: series.points
          .filter((point) => {
            const [x, y] = point;
            if (!Number.isFinite(x) || !Number.isFinite(y)) return false;
            if (xLog && x <= 0) return false;
            if (yLog && y <= 0) return false;
            return true;
          })
          .map(([x, y]) => [xLog ? Math.log10(x) : x, yLog ? Math.log10(y) : y] as [number, number]),
      }))
      .filter((series) => series.points.length >= 1);
  }, [graph.series, xLog, yLog]);

  const allPoints = React.useMemo(() => prepared.flatMap((series) => series.points), [prepared]);

  const bounds = React.useMemo(() => {
    if (allPoints.length === 0) return null;
    let xMin = Math.min(...allPoints.map((point) => point[0]));
    let xMax = Math.max(...allPoints.map((point) => point[0]));
    let yMin = Math.min(...allPoints.map((point) => point[1]));
    let yMax = Math.max(...allPoints.map((point) => point[1]));
    if (xMax === xMin) {
      xMin -= 1;
      xMax += 1;
    }
    if (yMax === yMin) {
      yMin -= 0.5;
      yMax += 0.5;
    }
    const xPad = (xMax - xMin) * 0.04;
    const yPad = (yMax - yMin) * 0.1;
    xMin -= xPad;
    xMax += xPad;
    yMin -= yPad;
    yMax += yPad;
    if (!yLog) {
      if (yMin > 0 && yMin < (yMax - yMin) * 0.5) yMin = 0;
      if (yMax < 0 && Math.abs(yMax) < (yMax - yMin) * 0.35) yMax = 0;
    }
    return { xMin, xMax, yMin, yMax };
  }, [allPoints, yLog]);

  const sx = React.useCallback(
    (value: number) => pad.left + ((value - (bounds?.xMin ?? 0)) / ((bounds?.xMax ?? 1) - (bounds?.xMin ?? 0))) * plotWidth,
    [bounds, plotWidth],
  );
  const sy = React.useCallback(
    (value: number) => height - pad.bottom - ((value - (bounds?.yMin ?? 0)) / ((bounds?.yMax ?? 1) - (bounds?.yMin ?? 0))) * plotHeight,
    [bounds, height, plotHeight],
  );

  if (graph.status === "indeterminate" || prepared.length === 0 || !bounds) {
    return (
      <div className="rounded-2xl border border-white/[0.07] bg-[#151518]/80 p-5">
        <div className="flex flex-wrap items-center gap-2">
          <LineChartIcon className="size-4 text-white/35" />
          <span className="text-sm font-medium text-white/80">{graph.title}</span>
          <span className="rounded-full border border-amber-400/25 bg-amber-400/10 px-2 py-0.5 text-[10px] text-amber-200">
            not computable yet
          </span>
        </div>
        <p className="mt-2 text-xs leading-relaxed text-white/45">
          {graph.notes[0] || "No finite data points are available for this graph."}
        </p>
        {graph.notes.length > 1 ? (
          <ul className="mt-2 list-disc space-y-1 pl-4 text-[11px] text-white/40">
            {graph.notes.slice(1).map((note) => (
              <li key={note}>{note}</li>
            ))}
          </ul>
        ) : null}
      </div>
    );
  }

  const xTicks = Array.from({ length: 5 }, (_, index) => bounds.xMin + ((bounds.xMax - bounds.xMin) * index) / 4);
  const yTicks = Array.from({ length: 5 }, (_, index) => bounds.yMin + ((bounds.yMax - bounds.yMin) * index) / 4);
  const zeroY = !yLog && bounds.yMin <= 0 && bounds.yMax >= 0 ? sy(0) : null;
  const markers = (graph.markers ?? []).filter((marker) => {
    if (!Number.isFinite(marker.x)) return false;
    if (xLog && marker.x <= 0) return false;
    const transformed = xLog ? Math.log10(marker.x) : marker.x;
    return transformed >= bounds.xMin && transformed <= bounds.xMax;
  });

  const exportCsv = () => {
    const rows = [["series_id", "series_label", "x", "x_unit", "y", "y_unit"]];
    for (const series of graph.series) {
      for (const point of series.points) {
        rows.push([
          series.id,
          series.label,
          String(point[0]),
          graph.x_unit,
          String(point[1]),
          series.unit || graph.y_unit,
        ]);
      }
    }
    downloadText(
      `${graph.recipe_id}.csv`,
      rows.map((row) => row.map((cell) => `"${cell.replace(/"/g, '""')}"`).join(",")).join("\n"),
      "text/csv",
    );
  };

  const exportSvg = () => {
    const svg = svgRef.current;
    if (!svg) return;
    const clone = svg.cloneNode(true) as SVGSVGElement;
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    rect.setAttribute("width", String(width));
    rect.setAttribute("height", String(height));
    rect.setAttribute("fill", "#151518");
    clone.insertBefore(rect, clone.firstChild);
    downloadText(`${graph.recipe_id}.svg`, clone.outerHTML, "image/svg+xml");
  };

  const onMouseMove = (event: React.MouseEvent<SVGSVGElement>) => {
    const boundsRect = event.currentTarget.getBoundingClientRect();
    if (boundsRect.width <= 0 || boundsRect.height <= 0) return;
    const svgX = ((event.clientX - boundsRect.left) / boundsRect.width) * width;
    const svgY = ((event.clientY - boundsRect.top) / boundsRect.height) * height;
    if (svgX < pad.left - 12 || svgX > width - pad.right + 12 || svgY < pad.top - 12 || svgY > height - pad.bottom + 12) {
      setHover(null);
      return;
    }
    const fraction = Math.max(0, Math.min(1, (svgX - pad.left) / plotWidth));
    const transformedX = bounds.xMin + fraction * (bounds.xMax - bounds.xMin);
    const dataX = xLog ? 10 ** transformedX : transformedX;
    const timeAxis = /time/i.test(graph.x_label) || graph.x_unit === "s";
    if (timeAxis) {
      let tooltipSeries = prepared.filter((series) => series.role !== "fit");
      if (tooltipSeries.length === 0) tooltipSeries = prepared;
      const entries: HoverEntry[] = [];
      for (const series of tooltipSeries) {
        let nearestPoint: [number, number] | null = null;
        let bestDx = 36;
        for (const point of series.points) {
          const dx = Math.abs(sx(point[0]) - svgX);
          if (dx < bestDx) {
            bestDx = dx;
            nearestPoint = point;
          }
        }
        if (nearestPoint) {
          entries.push({
            label: series.label,
            value: yLog ? 10 ** nearestPoint[1] : nearestPoint[1],
            unit: series.unit || graph.y_unit,
            color: series.color,
            px: sx(nearestPoint[0]),
            py: sy(nearestPoint[1]),
          });
        }
      }
      if (entries.length === 0) {
        setHover(null);
        return;
      }
      entries.sort((a, b) => a.label.localeCompare(b.label));
      setHover({ svgX, dataX, xUnit: graph.x_unit, entries });
      return;
    }
    let nearest: HoverPoint | null = null;
    let bestDistance = 42;
    for (const series of prepared) {
      for (const [tx, ty] of series.points) {
        const px = sx(tx);
        const py = sy(ty);
        const distance = Math.hypot(px - svgX, py - svgY);
        if (distance < bestDistance) {
          bestDistance = distance;
          nearest = {
            svgX: px,
            dataX: xLog ? 10 ** tx : tx,
            xUnit: graph.x_unit,
            entries: [{
              label: series.label,
              value: yLog ? 10 ** ty : ty,
              unit: series.unit || graph.y_unit,
              color: series.color,
              px,
              py,
            }],
          };
        }
      }
    }
    setHover(nearest);
  };

  const isHistogram = graph.kind === "histogram";
  const isScatter = graph.kind === "scatter";

  const content = (
    <div className="rounded-2xl border border-white/[0.07] bg-[#151518]/85 p-4">
      <div className="mb-3 flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="text-sm font-semibold tracking-tight text-white/90">{graph.title}</h3>
            {graph.recommended ? (
              <span className="rounded-full border border-white/20 bg-white/10 px-2 py-0.5 text-[9px] font-medium uppercase tracking-wide text-white/80">
                Auto-selected recipe
              </span>
            ) : null}
            {xLog || yLog ? (
              <span className="rounded-full border border-white/10 bg-white/[0.04] px-2 py-0.5 text-[9px] text-white/50">
                {xLog && yLog ? "log–log axes" : xLog ? "log x-axis" : "log y-axis"}
              </span>
            ) : null}
          </div>
          <div className="mt-1 flex flex-wrap gap-x-3 gap-y-1 text-[10px] text-white/40">
            <span>
              x: {labelWithUnit(graph.x_label, graph.x_unit)} · y: {labelWithUnit(graph.y_label, graph.y_unit)}
            </span>
            <span>
              {graph.selected_by && /openrouter|pplx|gemma|nemotron|model/i.test(graph.selected_by)
                ? "chosen from scene context"
                : `selected by ${graph.selected_by?.replace(/_/g, " ") ?? "local heuristics"}`}
            </span>
          </div>
        </div>
        <div className="flex items-center gap-1.5">
          {!expanded ? (
            <button
              type="button"
              onClick={() => setExpanded(true)}
              className="inline-flex items-center gap-1 rounded-lg border border-white/[0.08] bg-white/[0.03] px-2 py-1 text-[10px] text-white/55 transition-colors hover:border-white/20 hover:text-white"
              title="Fullscreen graph"
            >
              <Maximize2 className="size-3" /> Fullscreen
            </button>
          ) : null}
          <button
            type="button"
            onClick={exportCsv}
            className="inline-flex items-center gap-1 rounded-lg border border-white/[0.08] bg-white/[0.03] px-2 py-1 text-[10px] text-white/55 transition-colors hover:border-white/20 hover:text-white"
            title="Download data CSV"
          >
            <Download className="size-3" /> CSV
          </button>
          <button
            type="button"
            onClick={exportSvg}
            className="inline-flex items-center gap-1 rounded-lg border border-white/[0.08] bg-white/[0.03] px-2 py-1 text-[10px] text-white/55 transition-colors hover:border-white/20 hover:text-white"
            title="Download SVG figure"
          >
            <Download className="size-3" /> SVG
          </button>
        </div>
      </div>

      <div className="mb-2 flex flex-wrap gap-x-4 gap-y-1">
        {prepared.map((series) => (
          <div key={series.id} className="inline-flex items-center gap-1.5 text-[11px] text-white/65">
            <span
              className="inline-block h-[2px] w-4 rounded-full"
              style={{
                background: series.role === "fit" ? `repeating-linear-gradient(90deg, ${series.color} 0 4px, transparent 4px 7px)` : series.color,
              }}
            />
            <span>{series.label}</span>
            {series.unit ? <span className="text-white/30">({series.unit})</span> : null}
          </div>
        ))}
      </div>

      <div className="relative overflow-hidden rounded-xl border border-white/[0.05] bg-[#101013]">
        <svg
          ref={svgRef}
          viewBox={`0 0 ${width} ${height}`}
          className={onSeek ? "h-auto w-full cursor-crosshair select-none" : "h-auto w-full select-none"}
          role="img"
          aria-label={`${graph.title}: ${graph.y_label} against ${graph.x_label}`}
          onMouseMove={onMouseMove}
          onMouseLeave={() => setHover(null)}
          onClick={(event) => {
            if (!onSeek) return;
            const boundsRect = event.currentTarget.getBoundingClientRect();
            if (boundsRect.width <= 0) return;
            const localX = ((event.clientX - boundsRect.left) / boundsRect.width) * width;
            const fraction = (localX - pad.left) / plotWidth;
            if (fraction < 0 || fraction > 1) return;
            const transformed = bounds.xMin + fraction * (bounds.xMax - bounds.xMin);
            // Snap to the nearest measured sample (fit curves are skipped) so
            // the video jumps to the exact frame that produced the point —
            // clicking between samples still lands on a real observation.
            let snapped = transformed;
            let bestDistance = Infinity;
            for (const series of prepared) {
              if (series.role === "fit") continue;
              for (const point of series.points) {
                const distance = Math.abs(point[0] - transformed);
                if (distance < bestDistance) {
                  bestDistance = distance;
                  snapped = point[0];
                }
              }
            }
            const value = xLog ? 10 ** snapped : snapped;
            onSeek(value);
          }}
        >
          <rect x={0} y={0} width={width} height={height} fill="#101013" />
          {xTicks.map((tick, index) => (
            <g key={`x-grid-${index}`}>
              <line
                x1={sx(tick)}
                x2={sx(tick)}
                y1={pad.top}
                y2={height - pad.bottom}
                stroke="rgba(255,255,255,0.055)"
                strokeWidth={1}
              />
              <text
                x={sx(tick)}
                y={height - pad.bottom + 18}
                fontSize={10}
                fill="rgba(255,255,255,0.45)"
                textAnchor="middle"
              >
                {logTick(tick, xLog)}
              </text>
            </g>
          ))}
          {yTicks.map((tick, index) => (
            <g key={`y-grid-${index}`}>
              <line
                x1={pad.left}
                x2={width - pad.right}
                y1={sy(tick)}
                y2={sy(tick)}
                stroke="rgba(255,255,255,0.055)"
                strokeWidth={1}
              />
              <text
                x={pad.left - 9}
                y={sy(tick) + 3}
                fontSize={10}
                fill="rgba(255,255,255,0.45)"
                textAnchor="end"
              >
                {logTick(tick, yLog)}
              </text>
            </g>
          ))}
          {zeroY !== null ? (
            <line
              x1={pad.left}
              x2={width - pad.right}
              y1={zeroY}
              y2={zeroY}
              stroke="rgba(255,255,255,0.16)"
              strokeWidth={1}
            />
          ) : null}
          <line x1={pad.left} x2={pad.left} y1={pad.top} y2={height - pad.bottom} stroke="rgba(255,255,255,0.14)" />
          <line x1={pad.left} x2={width - pad.right} y1={height - pad.bottom} y2={height - pad.bottom} stroke="rgba(255,255,255,0.14)" />

          {markers.map((marker, index) => {
            const transformed = xLog ? Math.log10(marker.x) : marker.x;
            const markerX = sx(transformed);
            return (
              <g key={`marker-${index}`}>
                <line
                  x1={markerX}
                  x2={markerX}
                  y1={pad.top}
                  y2={height - pad.bottom}
                  stroke="#fbbf24"
                  strokeWidth={1}
                  strokeDasharray="3 4"
                  opacity={0.55}
                />
                {marker.label ? (
                  <text
                    x={markerX + 4}
                    y={pad.top + 12}
                    fontSize={9}
                    fill="#fbbf24"
                    opacity={0.85}
                    textAnchor="start"
                  >
                    {marker.label}
                  </text>
                ) : null}
              </g>
            );
          })}

          {prepared.map((series) => {
            const path = series.points
              .map(([x, y], index) => `${index === 0 ? "M" : "L"}${sx(x).toFixed(2)},${sy(y).toFixed(2)}`)
              .join(" ");
            if (isHistogram) {
              const baseline = sy(!yLog && bounds.yMin <= 0 && bounds.yMax >= 0 ? 0 : bounds.yMin);
              const step = series.points.length > 1
                ? Math.abs(sx(series.points[1][0]) - sx(series.points[0][0])) * 0.72
                : 18;
              return (
                <g key={series.id}>
                  {series.points.map(([x, y], index) => {
                    const barX = sx(x) - step / 2;
                    const barY = sy(y);
                    return (
                      <rect
                        key={`${series.id}-bar-${index}`}
                        x={barX}
                        y={Math.min(barY, baseline)}
                        width={Math.max(2, step)}
                        height={Math.max(1, Math.abs(baseline - barY))}
                        fill={series.color}
                        opacity={0.72}
                        rx={2}
                      />
                    );
                  })}
                </g>
              );
            }
            if (isScatter) {
              return (
                <g key={series.id}>
                  {series.points.map(([x, y], index) => (
                    <circle
                      key={`${series.id}-pt-${index}`}
                      cx={sx(x)}
                      cy={sy(y)}
                      r={3}
                      fill={series.color}
                      opacity={0.82}
                    />
                  ))}
                </g>
              );
            }
            return (
              <g key={series.id}>
                <path
                  d={path}
                  fill="none"
                  stroke={series.color}
                  strokeWidth={series.role === "fit" ? 1.8 : 2}
                  strokeDasharray={series.role === "fit" ? "5 4" : undefined}
                  strokeLinejoin="round"
                  strokeLinecap="round"
                  vectorEffect="non-scaling-stroke"
                />
                {series.points.length <= 80 ? (
                  series.points.map(([x, y], index) => (
                    <circle key={`${series.id}-dot-${index}`} cx={sx(x)} cy={sy(y)} r={2} fill={series.color} opacity={0.8} />
                  ))
                ) : null}
              </g>
            );
          })}

          <text
            x={pad.left + plotWidth / 2}
            y={height - 8}
            fontSize={11}
            fill="rgba(255,255,255,0.55)"
            textAnchor="middle"
          >
            {labelWithUnit(graph.x_label, graph.x_unit)}
          </text>
          <text
            x={16}
            y={pad.top + plotHeight / 2}
            fontSize={11}
            fill="rgba(255,255,255,0.55)"
            textAnchor="middle"
            transform={`rotate(-90 16 ${pad.top + plotHeight / 2})`}
          >
            {labelWithUnit(graph.y_label, graph.y_unit)}
          </text>

          {hover ? (
            <g pointerEvents="none">
              <line
                x1={hover.svgX}
                x2={hover.svgX}
                y1={pad.top}
                y2={height - pad.bottom}
                stroke="rgba(255,255,255,0.2)"
                strokeWidth={1}
                strokeDasharray="3 3"
              />
              {hover.entries.map((entry) => (
                <circle
                  key={`hover-${entry.label}`}
                  cx={entry.px}
                  cy={entry.py}
                  r={4.2}
                  fill={entry.color}
                  stroke="#ffffff"
                  strokeWidth={1.2}
                />
              ))}
              {(() => {
                const visible = hover.entries.slice(0, 6);
                const boxHeight = 30 + visible.length * 15;
                const boxWidth = 246;
                const boxX = Math.min(width - boxWidth - 8, Math.max(8, hover.svgX + 14));
                const boxY = Math.max(8, Math.min(height - boxHeight - 8, pad.top + 6));
                return (
                  <g transform={`translate(${boxX}, ${boxY})`}>
                    <rect width={boxWidth} height={boxHeight} rx={8} fill="#1d1d22" stroke="rgba(255,255,255,0.14)" />
                    <text x={10} y={17} fontSize={10} fill="rgba(255,255,255,0.6)">
                      {graph.x_label} = {axisValue(hover.dataX)} {hover.xUnit}
                    </text>
                    {visible.map((entry, index) => (
                      <g key={`row-${entry.label}`} transform={`translate(10, ${32 + index * 15})`}>
                        <circle cx={3} cy={-3} r={2.5} fill={entry.color} />
                        <text x={11} y={0} fontSize={9.5} fill="rgba(255,255,255,0.78)">
                          {entry.label.length > 21 ? `${entry.label.slice(0, 20)}…` : entry.label}
                        </text>
                        <text x={boxWidth - 12} y={0} fontSize={9.5} fill="rgba(255,255,255,0.92)" textAnchor="end">
                          {axisValue(entry.value)} {entry.unit}
                        </text>
                      </g>
                    ))}
                    {hover.entries.length > visible.length ? (
                      <text x={10} y={boxHeight - 5} fontSize={8} fill="rgba(255,255,255,0.35)">
                        +{hover.entries.length - visible.length} more series
                      </text>
                    ) : null}
                  </g>
                );
              })()}
            </g>
          ) : null}
        </svg>
      </div>

      {graph.notes.length > 0 || graph.limitations.length > 0 ? (
        <div className="mt-2.5 space-y-1 text-[10px] leading-relaxed text-white/40">
          {graph.notes.map((note) => (
            <div key={note} className="flex items-start gap-1.5">
              <Info className="mt-[1px] size-3 shrink-0 text-white/30" />
              <span>{note}</span>
            </div>
          ))}
          {graph.limitations.slice(0, 2).map((item) => (
            <div key={item} className="flex items-start gap-1.5">
              <span className="mt-[5px] size-1 shrink-0 rounded-full bg-white/25" />
              <span>{item}</span>
            </div>
          ))}
        </div>
      ) : null}
    </div>
  );

  if (expanded) {
    return createPortal(
      <div
        className="fixed inset-0 z-[120] flex flex-col bg-black/85 p-4 md:p-6"
        onMouseDown={(event) => {
          if (event.target === event.currentTarget) setExpanded(false);
        }}
      >
        <div className="mx-auto flex w-full max-w-5xl shrink-0 items-center justify-between gap-3 pb-2">
          <span className="truncate text-sm font-medium text-white/85">{graph.title}</span>
          <div className="flex shrink-0 items-center gap-1.5">
            <span className="hidden rounded-full border border-white/10 px-2 py-0.5 text-[10px] text-white/40 sm:block">
              Esc to exit
            </span>
            <button
              type="button"
              onClick={() => setExpanded(false)}
              className="rounded-lg border border-white/15 bg-white/[0.06] px-3 py-1 text-[11px] text-white/75 transition-colors hover:text-white"
            >
              Close
            </button>
          </div>
        </div>
        <div className="scrollbar-thin min-h-0 flex-1 overflow-y-auto rounded-xl border border-white/10 bg-[#151518]/95 p-4">
          {content}
        </div>
      </div>,
      document.body,
    );
  }
  return content;
}
