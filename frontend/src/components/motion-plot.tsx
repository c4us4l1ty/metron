"use client";

import * as React from "react";
import { formatNumber } from "@/lib/utils";

export interface SeriesPoint {
  x: number;
  y: number;
}

export interface MotionSeries {
  name: string;
  color: string;
  points: SeriesPoint[];
}

export interface PlotMarker {
  x: number;
  label?: string;
}

/**
 * Small dependency-free multi-series line chart for the console.
 * Keeps labels terse: one axis pair, a legend when needed, and optional
 * vertical markers (for example bounce times).
 */
export function MotionPlot({
  series,
  xLabel,
  yLabel,
  height = 250,
  markers,
  emptyText = "No data yet.",
  onSeek,
}: {
  series: MotionSeries[];
  xLabel: string;
  yLabel: string;
  height?: number;
  markers?: PlotMarker[];
  emptyText?: string;
  onSeek?: (x: number) => void;
}) {
  const usable = series.filter((entry) => entry.points.length >= 2);
  const all = usable.flatMap((entry) => entry.points);

  if (all.length < 2) {
    return (
      <div
        className="flex items-center justify-center rounded-xl border border-dashed px-4 text-sm text-muted-foreground"
        style={{ height }}
      >
        {emptyText}
      </div>
    );
  }

  const width = 760;
  const pad = { top: 16, right: 18, bottom: 36, left: 58 };
  let xMin = Math.min(...all.map((p) => p.x));
  let xMax = Math.max(...all.map((p) => p.x));
  let yMin = Math.min(...all.map((p) => p.y));
  let yMax = Math.max(...all.map((p) => p.y));
  if (xMax === xMin) {
    xMin -= 1;
    xMax += 1;
  }
  if (yMax === yMin) {
    yMin -= 1;
    yMax += 1;
  }
  const xPad = (xMax - xMin) * 0.03;
  const yPad = (yMax - yMin) * 0.1;
  xMin -= xPad;
  xMax += xPad;
  yMin -= yPad;
  yMax += yPad;
  if (yMin > 0 && yMin < (yMax - yMin) * 0.65) yMin = 0;
  if (yMax < 0 && Math.abs(yMax) < (yMax - yMin) * 0.35) yMax = 0;

  const sx = (v: number) => pad.left + ((v - xMin) / (xMax - xMin)) * (width - pad.left - pad.right);
  const sy = (v: number) => height - pad.bottom - ((v - yMin) / (yMax - yMin)) * (height - pad.top - pad.bottom);
  const xTicks = Array.from({ length: 5 }, (_, i) => xMin + ((xMax - xMin) * i) / 4);
  const yTicks = Array.from({ length: 4 }, (_, i) => yMin + ((yMax - yMin) * i) / 3);
  const activeMarkers = (markers ?? []).filter(
    (marker) => Number.isFinite(marker.x) && marker.x >= xMin && marker.x <= xMax,
  );

  return (
    <div className="rounded-xl border bg-background/40 p-3">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className={onSeek ? "h-auto w-full cursor-crosshair" : "h-auto w-full"}
        role="img"
        aria-label={`${yLabel} against ${xLabel}`}
        onClick={(event) => {
          if (!onSeek) return;
          const bounds = event.currentTarget.getBoundingClientRect();
          if (bounds.width <= 0) return;
          const localX = ((event.clientX - bounds.left) / bounds.width) * width;
          const fraction = (localX - pad.left) / (width - pad.left - pad.right);
          if (fraction < 0 || fraction > 1) return;
          onSeek(xMin + fraction * (xMax - xMin));
        }}
      >
        {activeMarkers.map((marker, index) => (
          <g key={`marker-${index}`}>
            <line
              x1={sx(marker.x)}
              x2={sx(marker.x)}
              y1={pad.top}
              y2={height - pad.bottom}
              stroke="oklch(0.82 0.15 80)"
              strokeWidth={1}
              strokeDasharray="3 4"
              opacity={0.55}
            />
            {marker.label ? (
              <text
                x={sx(marker.x)}
                y={pad.top + 10}
                fontSize={9}
                fill="oklch(0.82 0.15 80)"
                textAnchor="middle"
                opacity={0.9}
              >
                {marker.label}
              </text>
            ) : null}
          </g>
        ))}
        {yTicks.map((tick, i) => (
          <g key={`y${i}`}>
            <line x1={pad.left} x2={width - pad.right} y1={sy(tick)} y2={sy(tick)} stroke="currentColor" opacity={0.06} />
            <text x={pad.left - 8} y={sy(tick) + 3} fontSize={10} fill="currentColor" opacity={0.48} textAnchor="end">
              {formatNumber(tick, 2)}
            </text>
          </g>
        ))}
        {xTicks.map((tick, i) => (
          <g key={`x${i}`}>
            <line x1={sx(tick)} x2={sx(tick)} y1={pad.top} y2={height - pad.bottom} stroke="currentColor" opacity={0.05} />
            <text x={sx(tick)} y={height - pad.bottom + 15} fontSize={10} fill="currentColor" opacity={0.48} textAnchor="middle">
              {formatNumber(tick, 2)}
            </text>
          </g>
        ))}
        {yMin < 0 && yMax > 0 ? (
          <line
            x1={pad.left}
            x2={width - pad.right}
            y1={sy(0)}
            y2={sy(0)}
            stroke="currentColor"
            opacity={0.28}
            strokeDasharray="4 3"
          />
        ) : null}
        {usable.map((entry) => {
          const stride = Math.max(1, Math.ceil(entry.points.length / 320));
          const path = entry.points
            .filter((_, i) => i % stride === 0 || i === entry.points.length - 1)
            .map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.x).toFixed(2)},${sy(p.y).toFixed(2)}`)
            .join(" ");
          return (
            <path
              key={entry.name}
              d={path}
              fill="none"
              stroke={entry.color}
              strokeWidth={2}
              strokeLinejoin="round"
              strokeLinecap="round"
            />
          );
        })}
        <text x={width / 2} y={height - 5} fontSize={10} fill="currentColor" opacity={0.45} textAnchor="middle">
          {xLabel}
        </text>
        <text
          x={12}
          y={height / 2}
          fontSize={10}
          fill="currentColor"
          opacity={0.45}
          textAnchor="middle"
          transform={`rotate(-90 12 ${height / 2})`}
        >
          {yLabel}
        </text>
      </svg>
      {usable.length > 1 ? (
        <div className="mt-1 flex flex-wrap items-center gap-3 px-1 text-[11px] text-muted-foreground">
          {usable.map((entry) => (
            <span key={entry.name} className="inline-flex items-center gap-1.5">
              <span className="inline-block h-0.5 w-4 rounded-full" style={{ background: entry.color }} />
              {entry.name}
            </span>
          ))}
        </div>
      ) : null}
    </div>
  );
}

/**
 * The path an object drew, in the video's pixel frame.
 */
export function TrajectoryMap({
  points,
  width: naturalWidth,
  height: naturalHeight,
  label,
}: {
  points: SeriesPoint[];
  width?: number;
  height?: number;
  label: string;
}) {
  if (points.length < 2) {
    return (
      <div className="flex h-56 items-center justify-center rounded-xl border border-dashed px-4 text-center text-sm text-muted-foreground">
        No path yet.
      </div>
    );
  }
  const xs = points.map((p) => p.x);
  const ys = points.map((p) => p.y);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const boxW = 760;
  const boxH = 300;
  const frameW = naturalWidth && naturalHeight ? naturalWidth : Math.max(maxX, 1);
  const frameH = naturalWidth && naturalHeight ? naturalHeight : Math.max(maxY, 1);
  const scale = Math.min(boxW / frameW, boxH / frameH);
  const offX = (boxW - frameW * scale) / 2;
  const offY = (boxH - frameH * scale) / 2;
  const sx = (v: number) => offX + v * scale;
  const sy = (v: number) => offY + v * scale;
  const stride = Math.max(1, Math.ceil(points.length / 400));
  const path = points
    .filter((_, i) => i % stride === 0 || i === points.length - 1)
    .map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.x).toFixed(2)},${sy(p.y).toFixed(2)}`)
    .join(" ");
  const first = points[0];
  const last = points[points.length - 1];

  return (
    <div className="rounded-xl border bg-background/40 p-3">
      <svg viewBox={`0 0 ${boxW} ${boxH}`} className="h-auto w-full" role="img" aria-label={`${label} path`}>
        <rect x={sx(0)} y={sy(0)} width={frameW * scale} height={frameH * scale} fill="currentColor" opacity={0.03} rx={6} />
        <path d={path} fill="none" stroke="oklch(0.82 0.15 175)" strokeWidth={2.2} strokeLinejoin="round" strokeLinecap="round" opacity={0.9} />
        <circle cx={sx(first.x)} cy={sy(first.y)} r={5} fill="oklch(0.75 0.17 150)" />
        <circle cx={sx(last.x)} cy={sy(last.y)} r={5} fill="oklch(0.72 0.19 25)" />
      </svg>
    </div>
  );
}
