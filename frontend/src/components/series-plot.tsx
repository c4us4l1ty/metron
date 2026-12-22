"use client";

import * as React from "react";
import { formatNumber } from "@/lib/utils";

interface Point {
  id: string;
  x: number;
  y: number;
}

interface EventBand {
  label: string;
  start: number;
  end: number;
}

function extract(result: unknown): { points: Point[]; events: EventBand[]; xLabel: string; yLabel: string } {
  if (!result || typeof result !== "object") return { points: [], events: [], xLabel: "x", yLabel: "y" };
  const record = result as Record<string, unknown>;
  const world = (record.world_model && typeof record.world_model === "object"
    ? (record.world_model as Record<string, unknown>)
    : record) as Record<string, unknown>;
  const observations = Array.isArray(world.observations) ? world.observations : [];
  const points: Point[] = [];
  observations.forEach((entry, index) => {
    if (!entry || typeof entry !== "object") return;
    const item = entry as Record<string, unknown>;
    let x: number | null = null;
    let y: number | null = null;
    if (Array.isArray(item.coordinates) && item.coordinates.length >= 2) {
      if (typeof item.coordinates[0] === "number") x = item.coordinates[0];
      if (typeof item.coordinates[1] === "number") y = item.coordinates[1];
    } else {
      if (typeof item.x === "number") x = item.x;
      if (typeof item.y === "number") y = item.y;
      if (x === null && typeof item.timestamp_s === "number") x = item.timestamp_s;
    }
    if (x !== null && y !== null && Number.isFinite(x) && Number.isFinite(y)) {
      points.push({ id: String(item.id ?? index), x, y });
    }
  });
  const events: EventBand[] = [];
  const eventList = Array.isArray(world.event_hypotheses)
    ? world.event_hypotheses
    : Array.isArray(world.events)
      ? world.events
      : [];
  eventList.forEach((entry, index) => {
    if (!entry || typeof entry !== "object") return;
    const item = entry as Record<string, unknown>;
    if (typeof item.start_time_s === "number" && typeof item.end_time_s === "number") {
      events.push({
        label: String(item.event_type ?? item.id ?? `event ${index}`),
        start: item.start_time_s,
        end: item.end_time_s,
      });
    }
  });
  const summary = (record.input_summary && typeof record.input_summary === "object"
    ? (record.input_summary as Record<string, unknown>)
    : null) as Record<string, unknown> | null;
  return {
    points,
    events,
    xLabel: typeof summary?.x_label === "string" ? summary.x_label : "x (first coordinate)",
    yLabel: typeof summary?.y_label === "string" ? summary.y_label : "y (second coordinate)",
  };
}

export function SeriesPlot({ result }: { result: unknown }) {
  const { points, events, xLabel, yLabel } = React.useMemo(() => extract(result), [result]);

  if (points.length < 2) {
    return (
      <div className="flex h-56 items-center justify-center rounded-lg border border-dashed text-sm text-muted-foreground">
        Not enough numeric observations to plot.
      </div>
    );
  }

  const width = 760;
  const height = 340;
  const pad = { top: 16, right: 20, bottom: 42, left: 58 };
  const xs = points.map((point) => point.x);
  const ys = points.map((point) => point.y);
  let xMin = Math.min(...xs);
  let xMax = Math.max(...xs);
  let yMin = Math.min(...ys);
  let yMax = Math.max(...ys);
  if (xMax === xMin) {
    xMin -= 1;
    xMax += 1;
  }
  if (yMax === yMin) {
    yMin -= 1;
    yMax += 1;
  }
  const xPad = (xMax - xMin) * 0.04;
  const yPad = (yMax - yMin) * 0.08;
  xMin -= xPad;
  xMax += xPad;
  yMin -= yPad;
  yMax += yPad;

  const sx = (value: number) => pad.left + ((value - xMin) / (xMax - xMin)) * (width - pad.left - pad.right);
  const sy = (value: number) => height - pad.bottom - ((value - yMin) / (yMax - yMin)) * (height - pad.top - pad.bottom);
  const path = points
    .map((point, index) => `${index === 0 ? "M" : "L"}${sx(point.x).toFixed(2)},${sy(point.y).toFixed(2)}`)
    .join(" ");

  const xTicks = Array.from({ length: 5 }, (_, index) => xMin + ((xMax - xMin) * index) / 4);
  const yTicks = Array.from({ length: 5 }, (_, index) => yMin + ((yMax - yMin) * index) / 4);
  const stride = Math.max(1, Math.ceil(points.length / 120));
  const markers = points.filter((_, index) => index % stride === 0);
  const showBands = events.filter(
    (event) => Number.isFinite(event.start) && Number.isFinite(event.end) && event.end >= xMin && event.start <= xMax,
  );

  return (
    <div className="rounded-lg border bg-background/60 p-3">
      <svg viewBox={`0 0 ${width} ${height}`} className="h-auto w-full" role="img" aria-label="Observation series plot">
        <defs>
          <linearGradient id="plot-line" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stopColor="oklch(0.72 0.16 245)" />
            <stop offset="100%" stopColor="oklch(0.78 0.15 180)" />
          </linearGradient>
        </defs>
        {showBands.map((event, index) => {
          const startX = sx(Math.max(xMin, event.start));
          const endX = sx(Math.min(xMax, event.end));
          const bandWidth = Math.max(3, endX - startX);
          return (
            <g key={`${event.label}-${index}`}>
              <rect
                x={startX - bandWidth / 2}
                y={pad.top}
                width={bandWidth}
                height={height - pad.top - pad.bottom}
                fill="oklch(0.78 0.15 70)"
                opacity={0.18}
              />
              <text x={startX} y={pad.top + 12} fontSize={9} fill="oklch(0.78 0.15 70)" textAnchor="middle">
                {event.label}
              </text>
            </g>
          );
        })}
        {xTicks.map((tick, index) => (
          <g key={`x-${index}`}>
            <line x1={sx(tick)} x2={sx(tick)} y1={pad.top} y2={height - pad.bottom} stroke="currentColor" opacity={0.08} />
            <text x={sx(tick)} y={height - pad.bottom + 16} fontSize={10} fill="currentColor" opacity={0.55} textAnchor="middle">
              {formatNumber(tick, 3)}
            </text>
          </g>
        ))}
        {yTicks.map((tick, index) => (
          <g key={`y-${index}`}>
            <line x1={pad.left} x2={width - pad.right} y1={sy(tick)} y2={sy(tick)} stroke="currentColor" opacity={0.08} />
            <text x={pad.left - 8} y={sy(tick) + 3} fontSize={10} fill="currentColor" opacity={0.55} textAnchor="end">
              {formatNumber(tick, 3)}
            </text>
          </g>
        ))}
        <line x1={pad.left} x2={pad.left} y1={pad.top} y2={height - pad.bottom} stroke="currentColor" opacity={0.25} />
        <line x1={pad.left} x2={width - pad.right} y1={height - pad.bottom} y2={height - pad.bottom} stroke="currentColor" opacity={0.25} />
        <path d={path} fill="none" stroke="url(#plot-line)" strokeWidth={1.8} strokeLinejoin="round" strokeLinecap="round" />
        {markers.map((point) => (
          <circle key={point.id} cx={sx(point.x)} cy={sy(point.y)} r={2.2} fill="oklch(0.72 0.16 245)">
            <title>{`${point.id}: (${formatNumber(point.x)}, ${formatNumber(point.y)})`}</title>
          </circle>
        ))}
        <text x={width / 2} y={height - 8} fontSize={11} fill="currentColor" opacity={0.65} textAnchor="middle">
          {xLabel}
        </text>
        <text
          x={14}
          y={height / 2}
          fontSize={11}
          fill="currentColor"
          opacity={0.65}
          textAnchor="middle"
          transform={`rotate(-90 14 ${height / 2})`}
        >
          {yLabel}
        </text>
      </svg>
      <div className="mt-1 flex flex-wrap items-center justify-between gap-2 px-1 text-[11px] text-muted-foreground">
        <span>
          {points.length} observations · x ∈ [{formatNumber(Math.min(...xs), 3)}, {formatNumber(Math.max(...xs), 3)}] · y ∈ [
          {formatNumber(Math.min(...ys), 3)}, {formatNumber(Math.max(...ys), 3)}]
        </span>
        <span>Plot is an inspection aid, not a publication figure.</span>
      </div>
    </div>
  );
}
