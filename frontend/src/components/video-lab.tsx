"use client";

import * as React from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import {
  Activity,
  Box,
  Check,
  ChevronDown,
  Clock,
  Download,
  FileText,
  Film,
  LineChart,
  Loader2,
  Microscope,
  Palette,
  Pause,
  Play,
  RotateCcw,
  Ruler,
  Sparkles,
  Sprout,
  Sun,
  Target,
  Upload,
  Weight,
} from "lucide-react";
import { api, apiUrl } from "@/lib/api";
import type {
  LabChart,
  LabContext,
  LabContextEstimate,
  LabGraph,
  LabMeasurement,
  LabMode,
  LabSeries,
  SavedAnalysisSummary,
  StandardObject,
  VideoLabResult,
  VideoRecord,
} from "@/lib/types";
import { MotionPlot, type MotionSeries } from "@/components/motion-plot";
import { ScientificPlot } from "@/components/scientific-plot";
import { World3DViewer } from "@/components/world3d-viewer";
import { AnalysisPulse } from "@/components/analysis-pulse";
import { ExampleAnalyses } from "@/components/example-analyses";
import { SharkOcean } from "@/components/shark-ocean";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { cn, formatNumber } from "@/lib/utils";

interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

interface Point {
  x: number;
  y: number;
}

const PALETTE = ["#5eead4", "#7dd3fc", "#fbbf24", "#fb7185", "#c4b5fd", "#34d399"];
const NEWTONIAN_CORE_RECIPES = ["velocity_time", "acceleration_time", "velocity_vs_s", "acceleration_vs_s"];

const MODES: Array<{
  id: LabMode;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}> = [
  { id: "motion", label: "Motion", icon: Activity },
  { id: "growth", label: "Growth", icon: Sprout },
  { id: "color", label: "Color", icon: Palette },
  { id: "particles", label: "Particles", icon: Microscope },
  { id: "photometry", label: "Light", icon: Sun },
];

const PRIORITY: Record<LabMode, string[]> = {
  motion: ["peak-speed", "peak-acceleration", "peak-momentum", "oscillation-period", "gravity", "bounce-count", "peak-kinetic-energy", "impulse", "restitution", "median-speed"],
  growth: ["growth-rate", "doubling-time", "area-change", "growth-r2", "area-rate", "area-r2"],
  color: ["delta-e-max", "brightness-change", "hue-shift", "brightness-half-life"],
  particles: ["particle-count", "diffusion-coefficient", "anomalous-exponent", "mean-speed", "mean-drift-speed", "msd-fit-r2", "mean-track-duration"],
  photometry: ["period", "relative-variability", "mean-flux", "amplitude", "periodicity-r2"],
};

function clampRect(rect: Rect, width: number, height: number): Rect {
  const x = Math.max(0, Math.min(rect.x, width - 3));
  const y = Math.max(0, Math.min(rect.y, height - 3));
  const w = Math.max(3, Math.min(rect.w, width - x));
  const h = Math.max(3, Math.min(rect.h, height - y));
  return {
    x: Math.round(x),
    y: Math.round(y),
    w: Math.round(w),
    h: Math.round(h),
  };
}

function metricValue(value: number | null): string {
  if (value === null || !Number.isFinite(value)) return "—";
  const magnitude = Math.abs(value);
  if (magnitude >= 1000) return formatNumber(value, 0);
  if (magnitude >= 100) return formatNumber(value, 1);
  if (magnitude >= 10) return formatNumber(value, 2);
  return formatNumber(value, 3);
}

/** SI values are often small (metres) — keep enough significant digits. */
function siValue(value: number): string {
  const magnitude = Math.abs(value);
  if (magnitude !== 0 && magnitude < 0.01) return formatNumber(value, 5);
  if (magnitude < 1) return formatNumber(value, 4);
  return metricValue(value);
}

/** The SI estimates card: stamps when a scale exists, an unlock guide when not. */
function SiEstimatesCard({ result, onOpenScale }: { result: VideoLabResult; onOpenScale: () => void }) {
  const si = result.si_estimation ?? null;
  const stamped = result.measurements.filter(
    (measurement) =>
      (measurement.si && Number.isFinite(measurement.si.value)) ||
      ((!measurement.si || measurement.si.value == null) &&
        measurement.value != null &&
        /^(m|mm|cm|m\/|m²|J$|kg·)/.test(measurement.unit)),
  );
  if (stamped.length === 0 && !si) {
    return (
      <div className="rounded-xl border border-dashed border-white/10 bg-white/[0.02] px-3 py-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="min-w-0">
            <div className="text-[9.5px] font-semibold uppercase tracking-wide text-white/40">SI estimates</div>
            <p className="mt-1 text-[10.5px] leading-relaxed text-white/45">
              No metric scale yet — the values above stay in pixels. Pick a reference object (the box
              tightly wraps a standard object like a ball, coin or card), enter px/metre, or let the
              vision model identify the object: every derived SI value then carries its uncertainty.
            </p>
          </div>
          <button
            type="button"
            onClick={onOpenScale}
            className="shrink-0 rounded-lg border border-white/15 bg-white/[0.05] px-2.5 py-1.5 text-[10px] text-white/75 transition-colors hover:text-white"
          >
            Open Scale &amp; mass
          </button>
        </div>
      </div>
    );
  }
  const shown = stamped.slice(0, 6);
  return (
    <div className="rounded-xl border border-emerald-400/20 bg-emerald-400/[0.05] px-3 py-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 text-[9.5px] font-semibold uppercase tracking-wide text-emerald-200/85">
          <Ruler className="size-3" /> SI estimates
        </div>
        <span
          className={cn(
            "rounded-full border px-2 py-0.5 text-[9px]",
            si?.calibrated
              ? "border-sky-400/30 bg-sky-400/10 text-sky-200"
              : "border-amber-400/30 bg-amber-400/10 text-amber-200",
          )}
        >
          {si?.calibrated ? "calibrated scale" : "estimate · not a measurement"}
        </span>
      </div>
      {si?.basis ? <p className="mt-1 text-[9.5px] leading-relaxed text-white/40">{si.basis}</p> : null}
      <div className="mt-2 grid grid-cols-2 gap-1.5 sm:grid-cols-3">
        {shown.map((measurement) => {
          const stamp = measurement.si && Number.isFinite(measurement.si.value)
            ? measurement.si
            : { value: measurement.value as number, unit: measurement.unit, sigma: measurement.uncertainty };
          return (
            <div
              key={measurement.id}
              className="rounded-lg border border-white/[0.06] bg-black/25 px-2 py-1.5"
              title={measurement.note ?? undefined}
            >
              <div className="truncate text-[9px] uppercase tracking-wide text-white/35">{measurement.label}</div>
              <div className="mt-0.5 text-[12px] font-semibold tabular-nums text-white/90">
                {siValue(stamp.value)}
                {stamp.sigma != null && Number.isFinite(stamp.sigma) ? (
                  <span className="font-normal text-white/50"> ± {siValue(stamp.sigma)}</span>
                ) : null}
              </div>
              <div className="text-[9.5px] text-emerald-200/75">{stamp.unit}</div>
            </div>
          );
        })}
      </div>
      {stamped.length > shown.length ? (
        <div className="mt-1.5 text-[9.5px] text-white/35">+ {stamped.length - shown.length} more — see Details or CSV</div>
      ) : null}
      {si?.limitations?.[0] ? (
        <p className="mt-1.5 text-[9px] leading-relaxed text-white/30">{si.limitations[0]}</p>
      ) : null}
    </div>
  );
}

function seriesColor(index: number): string {
  return PALETTE[index % PALETTE.length];
}

interface VideoLabJob {
  id: string;
  status: "queued" | "running" | "succeeded" | "failed";
  progress?: Record<string, unknown> | null;
  error?: { code?: string; message?: string } | null;
  result_url?: string;
}

function describeStage(progress: Record<string, unknown> | null | undefined, fallback: string): string {
  if (!progress) return fallback;
  const stage = String(progress.stage ?? "");
  const mode = typeof progress.mode === "string" ? progress.mode : null;
  const processed = typeof progress.processed_frames === "number" ? progress.processed_frames : null;
  const tracked = typeof progress.tracked_frames === "number" ? progress.tracked_frames : null;
  switch (stage) {
    case "starting":
      return "Starting analysis…";
    case "tracking":
      if (processed !== null) return `Tracking selected object… ${processed} frame${processed === 1 ? "" : "s"} scanned`;
      return mode === "particles" ? "Detecting particles…" : mode === "photometry" ? "Measuring light curve…" : "Tracking selected object…";
    case "detecting":
      return "Detecting features across frames…";
    case "measuring_lightcurve":
      return "Measuring aperture light curve…";
    case "inferring":
      return `Computing scientific measurements…${tracked ? ` (${tracked} samples)` : ""}`;
    case "estimating_context":
      return "Estimating scene context & properties…";
    case "reconstructing_3d":
      return "Reconstructing 3D world & computing graphs…";
    case "complete":
      return "Finalising result…";
    case "failed":
      return "Analysis failed";
    default:
      return fallback;
  }
}

function confidenceTone(label: string): string {
  if (label === "high") return "text-emerald-300 border-emerald-400/30 bg-emerald-400/10";
  if (label === "medium") return "text-sky-300 border-sky-400/30 bg-sky-400/10";
  return "text-amber-300 border-amber-400/30 bg-amber-400/10";
}

function estimateValue(estimate: LabContextEstimate): string {
  if (Array.isArray(estimate.range) && estimate.range.length === 2) {
    return `${estimate.range[0]}–${estimate.range[1]}${estimate.unit ? ` ${estimate.unit}` : ""}`;
  }
  if (estimate.value !== null && estimate.value !== undefined && estimate.value !== "") {
    return `${estimate.value}${estimate.unit ? ` ${estimate.unit}` : ""}`;
  }
  return "";
}

export function VideoLab() {
  const searchParams = useSearchParams();
  const searchKey = searchParams?.toString() ?? "";
  const videoRef = React.useRef<HTMLVideoElement>(null);
  const canvasRef = React.useRef<HTMLCanvasElement>(null);
  const fileInputRef = React.useRef<HTMLInputElement>(null);
  const objectUrlRef = React.useRef<string | null>(null);
  const startRef = React.useRef<Point | null>(null);
  const movedRef = React.useRef(false);
  const uploadPromiseRef = React.useRef<Promise<string> | null>(null);
  const uploadGenerationRef = React.useRef(0);
  const userAdjustedRef = React.useRef(false);
  const autoAppliedRef = React.useRef<string | null>(null);
  const deepLinkHandledRef = React.useRef<string | null>(null);

  const [file, setFile] = React.useState<File | null>(null);
  const [uploadedVideoId, setUploadedVideoId] = React.useState<string | null>(null);
  const [videoSrc, setVideoSrc] = React.useState<string | null>(null);
  const [videoName, setVideoName] = React.useState("");
  const [natural, setNatural] = React.useState<{ width: number; height: number } | null>(null);
  const [selection, setSelection] = React.useState<Rect | null>(null);
  const [draft, setDraft] = React.useState<Rect | null>(null);
  const [dragActive, setDragActive] = React.useState(false);
  const [mode, setMode] = React.useState<LabMode>("motion");
  const [massKg, setMassKg] = React.useState("");
  const [pixelsPerMeter, setPixelsPerMeter] = React.useState("");
  const [sizeRefKey, setSizeRefKey] = React.useState("");
  const [standardObjects, setStandardObjects] = React.useState<StandardObject[]>([]);
  const [busyStage, setBusyStage] = React.useState<string | null>(null);
  const [busyProgress, setBusyProgress] = React.useState<Record<string, unknown> | null>(null);
  const [elapsed, setElapsed] = React.useState(0);
  const [jobId, setJobId] = React.useState<string | null>(null);
  const [error, setError] = React.useState<string | null>(null);
  const [result, setResult] = React.useState<VideoLabResult | null>(null);
  const [selectionTime, setSelectionTime] = React.useState(0);
  const [context, setContext] = React.useState<LabContext | null>(null);
  const [contextLoading, setContextLoading] = React.useState(false);
  const [contextError, setContextError] = React.useState<string | null>(null);
  const [activeChart, setActiveChart] = React.useState("");
  const [activeGraphRecipe, setActiveGraphRecipe] = React.useState("");
  const [activeTab, setActiveTab] = React.useState<"summary" | "graphs" | "physics" | "world" | "details">("summary");
  const [autoAppliedNote, setAutoAppliedNote] = React.useState<string | null>(null);
  const [savedResult, setSavedResult] = React.useState(false);
  const [playing, setPlaying] = React.useState(false);
  const [currentTime, setCurrentTime] = React.useState(0);
  const [duration, setDuration] = React.useState(0);
  const [recentVideos, setRecentVideos] = React.useState<VideoRecord[]>([]);

  React.useEffect(() => {
    return () => {
      if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current);
    };
  }, []);

  React.useEffect(() => {
    let cancelled = false;
    api<{ videos: VideoRecord[] }>("/v1/videos", { query: { limit: 6 } })
      .then((response) => {
        if (!cancelled) setRecentVideos(response.videos ?? []);
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, []);

  React.useEffect(() => {
    if (!playing) return;
    const timer = window.setInterval(() => {
      const video = videoRef.current;
      if (video) setCurrentTime(video.currentTime);
    }, 50);
    return () => window.clearInterval(timer);
  }, [playing]);

  const busy = Boolean(busyStage);
  React.useEffect(() => {
    if (!busy) return;
    const started = Date.now();
    setElapsed(0);
    const timer = window.setInterval(() => setElapsed((Date.now() - started) / 1000), 200);
    return () => window.clearInterval(timer);
  }, [busy]);

  // Fetch advisory scene context once the video is uploaded and whenever the
  // user finishes drawing a selection.  Estimates remain explicitly advisory.
  React.useEffect(() => {
    if (result) {
      setContextLoading(false);
      return;
    }
    if (!uploadedVideoId) {
      setContext(null);
      setContextError(null);
      setContextLoading(false);
      return;
    }
    // Already have a Scene estimate for this exact box (the auto-applied
    // suggestion) — re-fetching would run the vision model a second time
    // for an identical answer.
    if (
      selection &&
      context &&
      Array.isArray(context.suggested_bbox) &&
      context.suggested_bbox.length === 4 &&
      context.suggested_bbox[0] === selection.x &&
      context.suggested_bbox[1] === selection.y &&
      context.suggested_bbox[2] === selection.w &&
      context.suggested_bbox[3] === selection.h &&
      Math.abs((context.suggested_start_time_s ?? 0) - selectionTime) < 0.001
    ) {
      setContextLoading(false);
      return;
    }
    let cancelled = false;
    setContextLoading(true);
    setContextError(null);
    const timer = window.setTimeout(() => {
      const body: Record<string, unknown> = {
        video_id: uploadedVideoId,
        start_time_s: selectionTime,
      };
      if (selection) body.bbox = [selection.x, selection.y, selection.w, selection.h];
      api<{ video_id: string; context: LabContext }>("/v1/lab/context", { method: "POST", body })
        .then((response) => {
          if (!cancelled) setContext(response.context);
        })
        .catch((caught) => {
          if (!cancelled) setContextError(caught instanceof Error ? caught.message : String(caught));
        })
        .finally(() => {
          if (!cancelled) setContextLoading(false);
        });
    }, 180);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [uploadedVideoId, selection, selectionTime, result?.analysis_id]);

  // Standard-object catalogue for the Scale & mass reference picker (also
  // the SI-unlocks path that needs no vision model at all).
  React.useEffect(() => {
    let cancelled = false;
    api<{ objects: StandardObject[] }>("/v1/lab/standard_objects")
      .then((response) => {
        if (!cancelled) setStandardObjects(response.objects ?? []);
      })
      .catch(() => {
        /* picker degrades to px/metre only */
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const openScaleDetails = React.useCallback(() => {
    const element = document.getElementById("scale-mass-details");
    if (element instanceof HTMLDetailsElement) {
      element.open = true;
      element.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }, []);

  const clearAnalysis = () => {
    setResult(null);
    setSavedResult(false);
    setError(null);
    setBusyStage(null);
    setBusyProgress(null);
    setJobId(null);
    if (typeof window !== "undefined" && window.location.search.includes("analysis_id=")) {
      window.history.replaceState(null, "", "/lab");
    }
  };

  const resetVideo = () => {
    const video = videoRef.current;
    if (video) video.pause();
    if (objectUrlRef.current) {
      URL.revokeObjectURL(objectUrlRef.current);
      objectUrlRef.current = null;
    }
    uploadGenerationRef.current += 1;
    uploadPromiseRef.current = null;
    setFile(null);
    setUploadedVideoId(null);
    setVideoSrc(null);
    setVideoName("");
    setNatural(null);
    setSelection(null);
    setSelectionTime(0);
    setDraft(null);
    setResult(null);
    setContext(null);
    setContextError(null);
    setError(null);
    setBusyStage(null);
    setBusyProgress(null);
    setJobId(null);
    setActiveChart("");
    setActiveGraphRecipe("");
    setActiveTab("summary");
    setAutoAppliedNote(null);
    autoAppliedRef.current = null;
    userAdjustedRef.current = false;
    setPlaying(false);
    setCurrentTime(0);
    setDuration(0);
  };

  const startUpload = (nextFile: File): Promise<string> => {
    if (uploadPromiseRef.current) return uploadPromiseRef.current;
    const generation = uploadGenerationRef.current;
    setBusyStage("Uploading video…");
    const promise = (async () => {
      const form = new FormData();
      form.append("file", nextFile);
      const uploaded = await api<VideoRecord>("/v1/videos", { method: "POST", formData: form });
      if (uploadGenerationRef.current === generation) {
        setUploadedVideoId(uploaded.video_id);
        setRecentVideos((current) => [uploaded, ...current.filter((item) => item.video_id !== uploaded.video_id)].slice(0, 6));
        setBusyStage(null);
      }
      return uploaded.video_id;
    })().catch((caught) => {
      if (uploadGenerationRef.current === generation) setBusyStage(null);
      throw caught;
    });
    uploadPromiseRef.current = promise;
    promise.catch(() => undefined);
    return promise;
  };

  const chooseFile = (nextFile: File) => {
    if (!/\.(mp4|m4v|mov|avi|mkv|webm|mpg|mpeg)$/i.test(nextFile.name) && !nextFile.type.startsWith("video/")) {
      setError("Choose a video file.");
      return;
    }
    if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current);
    const url = URL.createObjectURL(nextFile);
    objectUrlRef.current = url;
    uploadGenerationRef.current += 1;
    uploadPromiseRef.current = null;
    setFile(nextFile);
    setUploadedVideoId(null);
    setVideoSrc(url);
    setVideoName(nextFile.name);
    setNatural(null);
    setSelection(null);
    setSelectionTime(0);
    setDraft(null);
    setResult(null);
    setContext(null);
    setContextError(null);
    setError(null);
    setBusyStage(null);
    setBusyProgress(null);
    setJobId(null);
    setActiveChart("");
    setActiveGraphRecipe("");
    setActiveTab("summary");
    setAutoAppliedNote(null);
    autoAppliedRef.current = null;
    userAdjustedRef.current = false;
    setPlaying(false);
    setCurrentTime(0);
    setDuration(0);
    void startUpload(nextFile);
  };

  const chooseRecent = (video: VideoRecord) => {
    if (objectUrlRef.current) {
      URL.revokeObjectURL(objectUrlRef.current);
      objectUrlRef.current = null;
    }
    uploadGenerationRef.current += 1;
    uploadPromiseRef.current = null;
    setFile(null);
    setUploadedVideoId(video.video_id);
    setVideoSrc(apiUrl(`/v1/videos/${video.video_id}/file`));
    setVideoName(video.original_filename || video.video_id);
    setNatural(null);
    setSelection(null);
    setSelectionTime(0);
    setDraft(null);
    setResult(null);
    setSavedResult(false);
    setContext(null);
    setContextError(null);
    setError(null);
    setBusyStage(null);
    setBusyProgress(null);
    setJobId(null);
    setActiveChart("");
    setActiveGraphRecipe("");
    setActiveTab("summary");
    setAutoAppliedNote(null);
    autoAppliedRef.current = null;
    userAdjustedRef.current = false;
    setPlaying(false);
    setCurrentTime(0);
    setDuration(0);
    if (typeof window !== "undefined" && window.location.search) {
      window.history.replaceState(null, "", "/lab");
    }
  };

  const loadSavedAnalysis = React.useCallback(async (analysisId: string) => {
    const record = await api<VideoLabResult>(`/v1/lab/analyses/${encodeURIComponent(analysisId)}`);
    if (objectUrlRef.current) {
      URL.revokeObjectURL(objectUrlRef.current);
      objectUrlRef.current = null;
    }
    uploadGenerationRef.current += 1;
    uploadPromiseRef.current = null;
    autoAppliedRef.current = null;
    userAdjustedRef.current = true;
    const videoId = record.video_id;
    setFile(null);
    setUploadedVideoId(videoId);
    setVideoSrc(videoId ? apiUrl(`/v1/videos/${videoId}/file`) : null);
    setVideoName(record.source?.filename || videoId || record.analysis_id);
    setNatural(null);
    const bbox = record.selection?.bbox;
    if (Array.isArray(bbox) && bbox.length === 4) {
      setSelection({ x: Number(bbox[0]), y: Number(bbox[1]), w: Number(bbox[2]), h: Number(bbox[3]) });
    } else {
      setSelection(null);
    }
    setSelectionTime(Number(record.tracking?.start_time_s ?? 0) || 0);
    setDraft(null);
    setMode(record.mode ?? "motion");
    setContext(record.context ?? null);
    setContextError(null);
    setContextLoading(false);
    setError(null);
    setBusyStage(null);
    setBusyProgress(null);
    setJobId(null);
    setAutoAppliedNote(null);
    setResult(record);
    setSavedResult(true);
    const requestedTab =
      typeof window !== "undefined" ? new URLSearchParams(window.location.search).get("tab") : null;
    setActiveTab(
      requestedTab === "graphs" || requestedTab === "physics" || requestedTab === "world" || requestedTab === "details"
        ? requestedTab
        : "summary",
    );
    setActiveChart(record.charts?.[0]?.id ?? "");
    const nextGraphs = record.graphs ?? [];
    const focusGraph = nextGraphs.find(
      (graph) => !NEWTONIAN_CORE_RECIPES.includes(graph.recipe_id) && graph.status === "computed",
    ) ?? nextGraphs[0];
    setActiveGraphRecipe(focusGraph?.recipe_id ?? "");
    setPlaying(false);
    setCurrentTime(Number(record.path?.[0]?.[0] ?? record.tracking?.start_time_s ?? 0) || 0);
    setDuration(Number(record.source?.duration_s ?? 0) || 0);
    deepLinkHandledRef.current = `a:${record.analysis_id}`;
    if (typeof window !== "undefined") {
      window.history.replaceState(null, "", `/lab?analysis_id=${encodeURIComponent(record.analysis_id)}`);
    }
  }, []);

  // Deep-links: /lab?analysis_id=... reopens a saved result without rerunning
  // anything; /lab?video_id=... resumes the latest saved analysis for a video.
  React.useEffect(() => {
    const params = new URLSearchParams(searchKey);
    const requestedAnalysis = params.get("analysis_id");
    const requestedVideo = params.get("video_id");
    const key = requestedAnalysis ? `a:${requestedAnalysis}` : requestedVideo ? `v:${requestedVideo}` : null;
    if (!key || deepLinkHandledRef.current === key) return;
    deepLinkHandledRef.current = key;
    let cancelled = false;
    if (requestedAnalysis) {
      loadSavedAnalysis(requestedAnalysis).catch((caught) => {
        if (!cancelled) setError(caught instanceof Error ? caught.message : String(caught));
      });
      return () => {
        cancelled = true;
      };
    }
    if (requestedVideo) {
      const existing = recentVideos.find((item) => item.video_id === requestedVideo);
      api<{ analyses: SavedAnalysisSummary[] }>("/v1/lab/analyses", {
        query: { video_id: requestedVideo, limit: 1 },
      })
        .then(async (response) => {
          if (cancelled) return;
          const latest = response.analyses?.[0];
          if (latest) {
            await loadSavedAnalysis(latest.analysis_id);
            return;
          }
          if (existing) {
            chooseRecent(existing);
            return;
          }
          const vids = await api<{ videos: VideoRecord[] }>("/v1/videos", { query: { limit: 200 } });
          const found = (vids.videos ?? []).find((item) => item.video_id === requestedVideo);
          if (found && !cancelled) chooseRecent(found);
        })
        .catch((caught) => {
          if (!cancelled) setError(caught instanceof Error ? caught.message : String(caught));
        });
    }
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [searchKey, recentVideos, uploadedVideoId]);

  const naturalPoint = (event: React.PointerEvent<HTMLCanvasElement>): Point | null => {
    const canvas = canvasRef.current;
    if (!canvas || !natural) return null;
    const bounds = canvas.getBoundingClientRect();
    if (bounds.width <= 0 || bounds.height <= 0) return null;
    return {
      x: Math.max(0, Math.min(natural.width, ((event.clientX - bounds.left) / bounds.width) * natural.width)),
      y: Math.max(0, Math.min(natural.height, ((event.clientY - bounds.top) / bounds.height) * natural.height)),
    };
  };

  const onPointerDown = (event: React.PointerEvent<HTMLCanvasElement>) => {
    userAdjustedRef.current = true;
    const point = naturalPoint(event);
    if (!point) return;
    startRef.current = point;
    movedRef.current = false;
    event.currentTarget.setPointerCapture(event.pointerId);
    setDraft({ x: point.x, y: point.y, w: 0, h: 0 });
    if (result) clearAnalysis();
  };

  const onPointerMove = (event: React.PointerEvent<HTMLCanvasElement>) => {
    const start = startRef.current;
    if (!start || !natural) return;
    const point = naturalPoint(event);
    if (!point) return;
    if (Math.hypot(point.x - start.x, point.y - start.y) > 2) movedRef.current = true;
    setDraft(clampRect({
      x: Math.min(start.x, point.x),
      y: Math.min(start.y, point.y),
      w: Math.abs(point.x - start.x),
      h: Math.abs(point.y - start.y),
    }, natural.width, natural.height));
  };

  const onPointerUp = (event: React.PointerEvent<HTMLCanvasElement>) => {
    const start = startRef.current;
    if (!start || !natural) return;
    try {
      event.currentTarget.releasePointerCapture(event.pointerId);
    } catch {
      // pointer capture may already be released
    }
    const point = naturalPoint(event) ?? start;
    let next: Rect;
    if (movedRef.current) {
      next = clampRect({
        x: Math.min(start.x, point.x),
        y: Math.min(start.y, point.y),
        w: Math.abs(point.x - start.x),
        h: Math.abs(point.y - start.y),
      }, natural.width, natural.height);
    } else {
      // A click selects a compact box around the clicked point.
      const side = Math.max(20, Math.min(180, Math.round(0.12 * Math.min(natural.width, natural.height))));
      next = clampRect({
        x: start.x - side / 2,
        y: start.y - side / 2,
        w: side,
        h: side,
      }, natural.width, natural.height);
    }
    startRef.current = null;
    movedRef.current = false;
    setDraft(null);
    setSelection(next);
    const time = videoRef.current?.currentTime ?? currentTime;
    setSelectionTime(Number.isFinite(time) ? time : 0);
    clearAnalysis();
  };

  const onPointerCancel = () => {
    startRef.current = null;
    movedRef.current = false;
    setDraft(null);
  };

  // Draw selection / trajectory / current object on the overlay canvas.
  React.useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !natural) return;
    canvas.width = natural.width;
    canvas.height = natural.height;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const { width, height } = natural;
    ctx.clearRect(0, 0, width, height);
    const unit = Math.max(1.5, width / 520);

    const box = draft ?? selection;
    if (box) {
      ctx.fillStyle = "rgba(2, 6, 23, 0.4)";
      const x = box.x;
      const y = box.y;
      const w = box.w;
      const h = box.h;
      if (y > 0) ctx.fillRect(0, 0, width, y);
      if (y + h < height) ctx.fillRect(0, y + h, width, height - (y + h));
      if (x > 0) ctx.fillRect(0, y, x, h);
      if (x + w < width) ctx.fillRect(x + w, y, width - (x + w), h);
      if (w > 0 && h > 0) {
        ctx.save();
        ctx.strokeStyle = "#5eead4";
        ctx.shadowColor = "rgba(94, 234, 212, 0.7)";
        ctx.shadowBlur = unit * 5;
        ctx.lineWidth = unit;
        ctx.strokeRect(x, y, w, h);
        ctx.restore();
        const corner = Math.min(w, h, unit * 8);
        ctx.strokeStyle = "#ccfbf1";
        ctx.lineWidth = unit * 1.8;
        for (const [cx, cy, dx, dy] of [
          [x, y, 1, 1],
          [x + w, y, -1, 1],
          [x, y + h, 1, -1],
          [x + w, y + h, -1, -1],
        ] as Array<[number, number, number, number]>) {
          ctx.beginPath();
          ctx.moveTo(cx + dx * corner, cy);
          ctx.lineTo(cx, cy);
          ctx.lineTo(cx, cy + dy * corner);
          ctx.stroke();
        }
      }
    }

    if (result && result.path.length > 1) {
      const path = result.path;
      ctx.save();
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.lineWidth = unit * 1.3;
      ctx.strokeStyle = "rgba(125, 211, 252, 0.35)";
      ctx.beginPath();
      path.forEach((point, index) => {
        const px = point[1];
        const py = point[2];
        if (index === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.strokeStyle = "rgba(94, 234, 212, 0.95)";
      ctx.shadowColor = "rgba(94, 234, 212, 0.6)";
      ctx.shadowBlur = unit * 4;
      ctx.beginPath();
      let started = false;
      for (const point of path) {
        if (point[0] > currentTime + 0.06) break;
        if (!started) {
          ctx.moveTo(point[1], point[2]);
          started = true;
        } else {
          ctx.lineTo(point[1], point[2]);
        }
      }
      ctx.stroke();
      ctx.restore();
    }

    if (result && result.tracks && result.tracks.length > 0) {
      result.tracks.forEach((track, trackIndex) => {
        if (track.points.length < 2) return;
        const color = seriesColor(trackIndex);
        ctx.save();
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.strokeStyle = color;
        ctx.globalAlpha = 0.7;
        ctx.lineWidth = unit * 1.1;
        ctx.beginPath();
        track.points.forEach((point, index) => {
          if (index === 0) ctx.moveTo(point[1], point[2]);
          else ctx.lineTo(point[1], point[2]);
        });
        ctx.stroke();
        let nearest = track.points[0];
        let bestDelta = Infinity;
        for (const point of track.points) {
          const delta = Math.abs(point[0] - currentTime);
          if (delta < bestDelta) {
            bestDelta = delta;
            nearest = point;
          }
        }
        ctx.globalAlpha = 1;
        ctx.fillStyle = color;
        ctx.shadowColor = color;
        ctx.shadowBlur = unit * 4;
        ctx.beginPath();
        ctx.arc(nearest[1], nearest[2], Math.max(3, unit * 2), 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      });
    }

    if (result && result.boxes.length > 0) {
      let nearest = result.boxes[0];
      let bestDelta = Infinity;
      for (const sample of result.boxes) {
        const delta = Math.abs(sample[0] - currentTime);
        if (delta < bestDelta) {
          bestDelta = delta;
          nearest = sample;
        }
      }
      const [, cx, cy, w, h] = nearest;
      ctx.save();
      ctx.strokeStyle = "rgba(125, 211, 252, 0.9)";
      ctx.lineWidth = unit;
      ctx.shadowColor = "rgba(125, 211, 252, 0.55)";
      ctx.shadowBlur = unit * 3;
      ctx.strokeRect(cx - w / 2, cy - h / 2, w, h);
      ctx.fillStyle = "#7dd3fc";
      ctx.beginPath();
      ctx.arc(cx, cy, Math.max(3, unit * 2.4), 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
  }, [natural, selection, draft, result, currentTime]);

  const requiresSelection = mode !== "particles";

  const applySuggestedMode = () => {
    if (!context) return;
    userAdjustedRef.current = true;
    if (context.suggested_mode !== mode) {
      setMode(context.suggested_mode);
      clearAnalysis();
    }
  };

  const applySuggestedSelection = () => {
    if (!context || !videoRef.current) return;
    userAdjustedRef.current = true;
    const bbox = context.suggested_bbox;
    const time = context.suggested_start_time_s ?? 0;
    if (context.suggested_mode !== mode) {
      setMode(context.suggested_mode);
      clearAnalysis();
    }
    if (Array.isArray(bbox) && bbox.length === 4) {
      const next = clampRect({ x: bbox[0], y: bbox[1], w: bbox[2], h: bbox[3] }, natural?.width ?? bbox[0] + bbox[2], natural?.height ?? bbox[1] + bbox[3]);
      videoRef.current.currentTime = time;
      setCurrentTime(time);
      setSelection(next);
      setSelectionTime(time);
      clearAnalysis();
    } else if (time > 0) {
      videoRef.current.currentTime = time;
      setCurrentTime(time);
    }
  };

  const applySuggestedMass = (estimate: LabContextEstimate) => {
    if (!Array.isArray(estimate.range) || estimate.range.length !== 2) return;
    const midpoint = (Number(estimate.range[0]) + Number(estimate.range[1])) / 2;
    if (!Number.isFinite(midpoint) || midpoint <= 0) return;
    setMassKg(String(Number(midpoint.toFixed(3))));
    if (result) clearAnalysis();
  };

  // Automatically apply a confident, non-ambiguous context suggestion once per
  // uploaded video when the user has not drawn a selection yet. This keeps a
  // live-demo upload to two clicks (drop video -> Analyze) while the box and
  // mode remain fully editable.
  React.useEffect(() => {
    if (!context || !natural || !uploadedVideoId || !videoRef.current) return;
    if (result || busyStage || selection || userAdjustedRef.current) return;
    if (context.requires_confirmation || context.confidence < 0.55) return;
    const bbox = context.suggested_bbox;
    if (!Array.isArray(bbox) || bbox.length !== 4) return;
    const key = `${uploadedVideoId}:${context.suggested_mode}:${context.content_type}:${JSON.stringify(bbox)}:${context.suggested_start_time_s}`;
    if (autoAppliedRef.current === key) return;
    const next = clampRect(
      { x: Number(bbox[0]), y: Number(bbox[1]), w: Number(bbox[2]), h: Number(bbox[3]) },
      natural.width,
      natural.height,
    );
    if (!Number.isFinite(next.w) || !Number.isFinite(next.h) || next.w < 4 || next.h < 4) return;
    autoAppliedRef.current = key;
    const time = Number(context.suggested_start_time_s ?? 0);
    const safeTime = Number.isFinite(time) && time >= 0 ? time : 0;
    setMode(context.suggested_mode);
    setSelection(next);
    setSelectionTime(safeTime);
    if (safeTime > 0 && videoRef.current) {
      videoRef.current.currentTime = safeTime;
      setCurrentTime(safeTime);
    }
    setResult(null);
    setError(null);
    setBusyStage(null);
    setBusyProgress(null);
    setJobId(null);
    setActiveChart("");
    setActiveGraphRecipe("");
    const selectionSource = context.target_selection?.source;
    const sourceNote = !selectionSource
      ? ""
      : selectionSource === "local_heuristics"
        ? " · box from local motion analysis"
        : ` · box from ${selectionSource}`;
    setAutoAppliedNote(
      `Suggestion applied: ${context.suggested_mode} · ${context.content_type.replace(/_/g, " ")} ` +
        `(${Math.round(context.confidence * 100)}% context confidence)${sourceNote}. ` +
        `Adjust the box if needed, then press Analyze.`,
    );
  }, [context, natural, uploadedVideoId, result, busyStage, selection]);

  const analyze = async () => {
    if (!natural || !videoSrc) return;
    if (requiresSelection && !selection) return;
    let mass: number | null = null;
    if (massKg.trim() !== "") {
      mass = Number(massKg);
      if (!Number.isFinite(mass) || mass <= 0) {
        setError("Mass must be a positive number (or leave blank to keep momentum/energy indeterminate).");
        return;
      }
    }
    let ppm: number | null = null;
    if (pixelsPerMeter.trim()) {
      ppm = Number(pixelsPerMeter);
      if (!Number.isFinite(ppm) || ppm <= 0) {
        setError("Scale must be a positive number (pixels per metre).");
        return;
      }
    }
    setError(null);
    setBusyProgress(null);
    setJobId(null);
    try {
      let videoId = uploadedVideoId;
      if (!videoId) {
        if (!file) throw new Error("No video file available.");
        const pending = uploadPromiseRef.current ?? startUpload(file);
        videoId = await pending;
      }
      setBusyStage("Analyzing video…");
      const body: Record<string, unknown> = {
        video_id: videoId,
        mode,
      };
      if (selection) {
        body.bbox = [selection.x, selection.y, selection.w, selection.h];
        body.start_time_s = selectionTime;
      }
      if (mass !== null) body.mass_kg = mass;
      if (ppm !== null) body.pixels_per_meter = ppm;
      if (sizeRefKey) {
        body.parameters = {
          ...((body.parameters as Record<string, unknown> | undefined) ?? {}),
          size_reference: { object_key: sizeRefKey },
        };
      }
      const created = await api<VideoLabJob>("/v1/lab/jobs", { method: "POST", body });
      setJobId(created.id);
      let job = created;
      for (let attempt = 0; attempt < 400; attempt += 1) {
        if (job.status === "succeeded") break;
        if (job.status === "failed") {
          throw new Error(job.error?.message || "Video analysis failed");
        }
        await new Promise((resolve) => window.setTimeout(resolve, 350));
        job = await api<VideoLabJob>(`/v1/lab/jobs/${created.id}`);
        setBusyProgress(job.progress ?? null);
      }
      if (job.status !== "succeeded") {
        throw new Error("Video analysis is taking longer than expected; check the job list or try a shorter clip.");
      }
      const response = await api<VideoLabResult>(`/v1/lab/jobs/${created.id}/result`);
      setResult(response);
      setSavedResult(true);
      setActiveTab("summary");
      deepLinkHandledRef.current = `a:${response.analysis_id}`;
      if (typeof window !== "undefined") {
        window.history.replaceState(null, "", `/lab?analysis_id=${encodeURIComponent(response.analysis_id)}`);
        window.dispatchEvent(new Event("metron:analyses-updated"));
      }
      if (response.context) setContext(response.context);
      setActiveChart(response.charts[0]?.id ?? "");
      const nextGraphs = response.graphs ?? [];
      const focusGraph = nextGraphs.find(
        (graph) => !NEWTONIAN_CORE_RECIPES.includes(graph.recipe_id) && graph.status === "computed",
      ) ?? nextGraphs[0];
      setActiveGraphRecipe(focusGraph?.recipe_id ?? "");
      setBusyStage(null);
      setBusyProgress(null);
      const startTime = response.path[0]?.[0] ?? selectionTime;
      const video = videoRef.current;
      if (video) {
        video.pause();
        video.currentTime = Math.max(0, Math.min(duration || startTime, startTime));
      }
      setCurrentTime(Math.max(0, startTime));
    } catch (caught) {
      setBusyStage(null);
      setBusyProgress(null);
      setError(caught instanceof Error ? caught.message : String(caught));
    }
  };

  const togglePlay = () => {
    const video = videoRef.current;
    if (!video) return;
    if (video.paused) {
      if (video.ended) video.currentTime = 0;
      void video.play();
    } else {
      video.pause();
    }
  };

  const orderedMeasurements = React.useMemo<LabMeasurement[]>(() => {
    if (!result) return [];
    const byId = new Map(result.measurements.map((item) => [item.id, item]));
    const ordered: LabMeasurement[] = [];
    for (const id of PRIORITY[result.mode]) {
      const item = byId.get(id);
      if (item && item.value !== null) ordered.push(item);
    }
    for (const item of result.measurements) {
      if (item.value !== null && !ordered.some((existing) => existing.id === item.id)) ordered.push(item);
    }
    return ordered;
  }, [result]);

  const chartDefinition: LabChart | null = React.useMemo(() => {
    if (!result) return null;
    return result.charts.find((chart) => chart.id === activeChart) ?? result.charts[0] ?? null;
  }, [result, activeChart]);

  const chartSeries = React.useMemo<MotionSeries[]>(() => {
    if (!result || !chartDefinition) return [];
    const byId = new Map<string, LabSeries>(result.series.map((series) => [series.id, series]));
    return chartDefinition.series_ids
      .map((seriesId, index) => {
        const series = byId.get(seriesId);
        if (!series) return null;
        return {
          name: series.label,
          color: seriesColor(index),
          points: series.points.map(([x, y]) => ({ x, y })),
        };
      })
      .filter((item): item is MotionSeries => item !== null);
  }, [result, chartDefinition]);

  const chartMarkers = React.useMemo(() => {
    if (!chartDefinition?.markers) return undefined;
    return chartDefinition.markers.map((x) => ({ x }));
  }, [chartDefinition]);

  const graphList = React.useMemo(() => result?.graphs ?? [], [result]);

  const restitutionValue = React.useMemo(() => {
    const fit = result?.motion_model?.restitution_fit?.value;
    if (typeof fit === "number" && Number.isFinite(fit)) return fit;
    const kernel = result?.measurements.find((measurement) => measurement.id === "restitution")?.value;
    return typeof kernel === "number" && Number.isFinite(kernel) ? kernel : null;
  }, [result]);

  const gravitySi = React.useMemo(
    () => result?.measurements.find((measurement) => measurement.id === "gravity" && measurement.si)?.si ?? null,
    [result],
  );

  const featuredGraphs = React.useMemo(() => {
    if (!result || graphList.length === 0) return [];
    if (result.mode === "motion") {
      return NEWTONIAN_CORE_RECIPES
        .map((recipeId) => graphList.find((graph) => graph.recipe_id === recipeId && graph.status === "computed"))
        .filter((graph): graph is LabGraph => Boolean(graph));
    }
    return graphList.filter((graph) => graph.status === "computed" && graph.recommended).slice(0, 4);
  }, [result, graphList]);

  const otherGraphs = React.useMemo(
    () => graphList.filter((graph) => !featuredGraphs.some((featured) => featured.recipe_id === graph.recipe_id)),
    [graphList, featuredGraphs],
  );

  const activeGraph = React.useMemo(() => {
    if (otherGraphs.length === 0) return null;
    return (
      otherGraphs.find((graph) => graph.recipe_id === activeGraphRecipe) ??
      otherGraphs.find((graph) => graph.status === "computed") ??
      otherGraphs[0]
    );
  }, [otherGraphs, activeGraphRecipe]);

  const seekForGraph = React.useCallback((graph: LabGraph | null) => {
    if (!graph) return undefined;
    const timeAxis = graph.x_unit === "s" && graph.x_label.toLowerCase().includes("time");
    if (!timeAxis || graph.status !== "computed") return undefined;
    return (x: number) => {
      const video = videoRef.current;
      const next = Math.max(0, Math.min(duration || x, x));
      if (video) {
        video.currentTime = next;
        // Scrub semantics: land on the clicked frame and hold it.
        video.pause();
      }
      setPlaying(false);
      setCurrentTime(next);
    };
  }, [duration]);

  const graphSeek = React.useMemo(() => seekForGraph(activeGraph), [activeGraph, seekForGraph]);

  const selectedMode = MODES.find((item) => item.id === mode) ?? MODES[0];
  const SelectedModeIcon = selectedMode.icon;

  const downloadResult = (format: "json" | "csv", payload: VideoLabResult) => {
    let content: string;
    let mime: string;
    let extension: string;
    if (format === "json") {
      content = JSON.stringify(payload, null, 2);
      mime = "application/json";
      extension = "json";
    } else {
      const rows = [
        ["id", "label", "value", "unit", "uncertainty", "status", "method"],
        ...payload.measurements.map((item) => [
          item.id,
          item.label,
          item.value ?? "",
          item.unit,
          item.uncertainty ?? "",
          item.status,
          item.method,
        ]),
      ];
      content = rows
        .map((row) => row.map((cell) => `"${String(cell).replace(/"/g, '""')}"`).join(","))
        .join("\n");
      mime = "text/csv";
      extension = "csv";
    }
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `${payload.analysis_id || "metron"}-${payload.mode}.${extension}`;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    URL.revokeObjectURL(url);
  };

  const motionModel = result?.motion_model ?? null;
  const credibleArcs = (motionModel?.arc_fits ?? []).filter((arc) => arc.fit_credible !== false);
  const measurementById = (id: string) => result?.measurements?.find((m) => m.id === id) ?? null;
  const dampingRatio = measurementById("damping-ratio");
  const qualityFactor = measurementById("quality-factor");
  const energyPerCycle = measurementById("energy-per-cycle");
  const bounceDecay = measurementById("bounce-height-decay");
  const restitutionRows = React.useMemo(() => {
    const fit = motionModel?.restitution_fit as { values?: unknown; height_pairs?: unknown } | null | undefined;
    const rows = Array.isArray(fit?.values)
      ? (fit.values as unknown[])
          .filter(
            (row): row is [number, number, number, string] =>
              Array.isArray(row) &&
              typeof row[0] === "number" &&
              typeof row[1] === "number" &&
              typeof row[2] === "number",
          )
          .map((row) => ({ t: row[0], before: row[1], after: row[2], label: typeof row[3] === "string" ? row[3] : "" }))
      : [];
    const pairs = Array.isArray(fit?.height_pairs)
      ? (fit.height_pairs as unknown[])
          .filter(
            (pair): pair is [number, number] =>
              Array.isArray(pair) &&
              typeof pair[0] === "number" &&
              typeof pair[1] === "number" &&
              (pair[0] as number) > 0 &&
              (pair[1] as number) > 0,
          )
      : [];
    return { rows, pairs };
  }, [motionModel]);
  const oscillationResult = result?.domain_results?.physics_oscillation as
    | { models?: Array<Record<string, unknown>> }
    | undefined;
  const oscillationModel = oscillationResult?.models?.[0];

  const hasWorld = Boolean(result?.world3d && result.world3d.status !== "disabled");
  const resultTabs: Array<{
    id: "summary" | "graphs" | "physics" | "world" | "details";
    label: string;
    icon: React.ComponentType<{ className?: string }>;
  }> = [
    { id: "summary", label: "Summary", icon: Activity },
    ...(graphList.length > 0 ? [{ id: "graphs" as const, label: "Graphs", icon: LineChart }] : []),
    ...(motionModel || oscillationModel ? [{ id: "physics" as const, label: "Physics", icon: Sparkles }] : []),
    ...(hasWorld ? [{ id: "world" as const, label: "3D", icon: Box }] : []),
    { id: "details", label: "Details", icon: FileText },
  ];
  const currentTab = resultTabs.some((tab) => tab.id === activeTab) ? activeTab : "summary";

  return (
    <div className="relative -mx-4 -my-5 flex flex-col px-4 py-3 sm:-mx-6 sm:px-6 lg:-mx-8 lg:-my-7 lg:h-screen lg:overflow-hidden lg:px-8 lg:py-4">
      {/* ASCII sharks behind the empty lab (same ocean as Home), hidden once a clip loads. */}
      {!videoSrc ? (
        <div className="pointer-events-none fixed inset-0 z-0 overflow-hidden" aria-hidden>
          <div className="absolute inset-0 opacity-[0.85]">
            <SharkOcean className="h-full w-full" />
          </div>
          <div className="absolute inset-0 bg-[radial-gradient(ellipse_74%_60%_at_50%_34%,rgba(11,11,13,0.68)_0%,rgba(11,11,13,0.3)_55%,rgba(11,11,13,0.8)_100%)]" />
        </div>
      ) : null}
      {busyStage ? <AnalysisPulse stageLabel={busyStage} progress={busyProgress} elapsed={elapsed} /> : null}
      <div className="relative z-10 flex shrink-0 items-center justify-between gap-3 pb-3">
        <div className="flex min-w-0 items-center gap-2.5">
          <div className="flex size-8 shrink-0 items-center justify-center rounded-xl border border-white/[0.08] bg-white/[0.04] text-white/70">
            <Film className="size-4" />
          </div>
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <h1 className="text-[17px] font-semibold tracking-tight text-white">Video Lab</h1>
              {savedResult && result ? (
                <span className="inline-flex items-center gap-1 rounded-full border border-emerald-400/25 bg-emerald-400/10 px-2 py-0.5 text-[9px] font-medium uppercase tracking-wide text-emerald-300">
                  <Check className="size-2.5" /> Saved
                </span>
              ) : null}
            </div>
            {videoSrc ? (
              <p className="max-w-[42vw] truncate text-[10.5px] text-white/35">{videoName}</p>
            ) : (
              <p className="text-[10.5px] text-white/35">Drop a clip, select an object, get evidence-backed numbers and graphs.</p>
            )}
          </div>
        </div>
        {videoSrc ? (
          <Button variant="ghost" size="sm" onClick={resetVideo} className="h-8 shrink-0 text-[11px] text-white/55 hover:text-white">
            <RotateCcw className="size-3.5" /> New video
          </Button>
        ) : null}
      </div>

      <input
        ref={fileInputRef}
        type="file"
        accept="video/*,.avi,.mkv,.mov,.m4v,.webm"
        className="hidden"
        onChange={(event) => {
          const next = event.target.files?.[0];
          if (next) chooseFile(next);
          event.target.value = "";
        }}
      />

      {!videoSrc ? (
        <div className="relative z-10 flex min-h-0 flex-1 flex-col items-center gap-7 overflow-y-auto pb-8 pt-2">
          <div
            onDragOver={(event) => {
              event.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={(event) => {
              event.preventDefault();
              setDragActive(false);
              const next = event.dataTransfer.files?.[0];
              if (next) chooseFile(next);
            }}
            className={cn(
              "flex w-full max-w-2xl flex-col items-center justify-center rounded-[28px] border border-dashed px-6 py-12 text-center transition-all",
              dragActive
                ? "border-white/50 bg-white/[0.06] shadow-[0_0_60px_-24px_rgba(255,255,255,0.22)]"
                : "border-white/[0.1] bg-[#151518]/75 hover:border-white/[0.2] hover:bg-[#18181b]/80",
            )}
          >
            <div className="flex size-14 items-center justify-center rounded-2xl border border-white/[0.08] bg-white/[0.04] text-white/70">
              {busyStage ? <Loader2 className="size-5 animate-spin" /> : <Upload className="size-5" />}
            </div>
            <h2 className="mt-4 text-lg font-medium tracking-tight text-white">
              {busyStage ?? "Drop a video to analyze"}
            </h2>
            <p className="mt-1 max-w-sm text-[11.5px] leading-relaxed text-white/40">
              Bouncing ball, pendulum, plant growth or any short clip. Everything runs locally and is saved to History automatically.
            </p>
            <Button
              className="mt-5 bg-white text-[#0c1424] hover:bg-white/90"
              onClick={() => fileInputRef.current?.click()}
              disabled={Boolean(busyStage)}
            >
              <Upload className="size-4" /> Choose a video
            </Button>
            <p className="mt-3 text-[10px] text-white/25">MP4 · MOV · WebM · AVI · a 3–10 s clip works best</p>
            <Link
              href="/domains"
              className="mt-2.5 text-[11px] text-sky-300/70 transition-colors hover:text-sky-200"
            >
              or analyze a dataset — spectrum · growth curve · light curve · sensor log →
            </Link>
          </div>
          <ExampleAnalyses />
        </div>
      ) : null}

      {videoSrc ? (
        <div className="grid min-h-0 flex-1 gap-3.5 lg:grid-cols-[minmax(0,1.15fr)_minmax(0,0.85fr)]">
          {/* RIGHT: video + compact controls (first on mobile) */}
          <div className="flex min-h-0 flex-col gap-2.5 lg:order-2">
            <div className="flex shrink-0 justify-center rounded-2xl border border-white/[0.07] bg-black/80 p-2 shadow-2xl shadow-black/30">
              <div
                className="relative w-full overflow-hidden rounded-xl bg-black"
                style={natural ? { aspectRatio: `${natural.width} / ${natural.height}`, maxWidth: `calc(40vh * ${natural.width} / ${natural.height})` } : { minHeight: 200 }}
              >
                <video
                  ref={videoRef}
                  src={videoSrc}
                  playsInline
                  className="absolute inset-0 h-full w-full object-contain"
                  onLoadedMetadata={(event) => {
                    const target = event.currentTarget;
                    if (target.videoWidth > 0 && target.videoHeight > 0) {
                      setNatural({ width: target.videoWidth, height: target.videoHeight });
                    }
                    const total = Number.isFinite(target.duration) ? target.duration : 0;
                    setDuration(total);
                    if (currentTime > 0.01) {
                      const clamped = total > 0 ? Math.min(currentTime, total) : currentTime;
                      try {
                        target.currentTime = clamped;
                      } catch {
                        // seeking before the media is seekable is safely ignored
                      }
                    }
                  }}
                  onTimeUpdate={(event) => setCurrentTime(event.currentTarget.currentTime)}
                  onPlay={() => setPlaying(true)}
                  onPause={() => setPlaying(false)}
                  onEnded={() => setPlaying(false)}
                  onError={() => setError("This browser could not decode that video.")}
                />
                <canvas
                  ref={canvasRef}
                  className="absolute inset-0 h-full w-full touch-none cursor-crosshair"
                  onPointerDown={onPointerDown}
                  onPointerMove={onPointerMove}
                  onPointerUp={onPointerUp}
                  onPointerCancel={onPointerCancel}
                />
                {!selection && !draft && mode !== "particles" ? (
                  <div className="pointer-events-none absolute bottom-2 left-1/2 -translate-x-1/2 whitespace-nowrap rounded-full border border-white/10 bg-black/65 px-2.5 py-1 text-[10px] text-white/85 backdrop-blur">
                    Scrub to a clear frame, then drag over the object
                  </div>
                ) : null}
              </div>
            </div>

            <div className="flex shrink-0 items-center gap-2 rounded-xl border border-white/[0.06] bg-[#151518]/80 px-2 py-1.5">
              <Button size="icon" variant="ghost" className="size-7" onClick={togglePlay} aria-label="Play or pause">
                {playing ? <Pause className="size-3.5" /> : <Play className="size-3.5" />}
              </Button>
              <span className="w-[86px] shrink-0 font-mono text-[10px] tabular-nums text-white/45">
                {currentTime.toFixed(2)} / {duration > 0 ? duration.toFixed(2) : "—"} s
              </span>
              <input
                type="range"
                min={0}
                max={duration > 0 ? duration : 0}
                step={0.01}
                value={Math.min(currentTime, duration || 0)}
                onChange={(event) => {
                  const next = Number(event.target.value);
                  const video = videoRef.current;
                  if (video) video.currentTime = next;
                  setCurrentTime(next);
                }}
                className="h-1 min-w-0 flex-1 cursor-pointer accent-[color:var(--primary)]"
                aria-label="Video time"
              />
            </div>

            <div className="shrink-0 rounded-2xl border border-white/[0.07] bg-[#151518]/85 p-2.5">
              <div className="grid grid-cols-5 gap-1">
                {MODES.map((item) => {
                  const Icon = item.icon;
                  const active = mode === item.id;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      onClick={() => {
                        userAdjustedRef.current = true;
                        setMode(item.id);
                        clearAnalysis();
                      }}
                      className={cn(
                        "flex flex-col items-center gap-0.5 rounded-lg border px-1 py-1.5 text-[10px] font-medium transition-all",
                        active
                          ? "border-primary/55 bg-primary/10 text-primary"
                          : "border-transparent bg-white/[0.025] text-white/40 hover:border-white/[0.1] hover:text-white/75",
                      )}
                      title={item.label}
                    >
                      <Icon className="size-3.5" />
                      {item.label}
                    </button>
                  );
                })}
              </div>

              <div className="mt-2.5 flex items-center gap-2">
                <div className="min-w-0 flex-1 text-[10px] leading-snug text-white/38">
                  {selection ? (
                    <span className="font-mono">
                      {selection.x},{selection.y} · {selection.w}×{selection.h}px · {selectionTime.toFixed(2)}s
                    </span>
                  ) : mode === "particles" ? (
                    "Particles scan the full frame."
                  ) : (
                    "Draw a box around the object on the video."
                  )}
                </div>
                <Button
                  className="h-8 shrink-0 px-3 text-[11px] shadow-[0_0_28px_-14px] shadow-primary/70"
                  onClick={() => void analyze()}
                  disabled={(!selection && requiresSelection) || Boolean(busyStage)}
                >
                  {busyStage ? (
                    <>
                      <Loader2 className="size-3.5 animate-spin" /> Analyzing…
                    </>
                  ) : (
                    <>
                      <Sparkles className="size-3.5" />
                      {mode === "particles"
                        ? selection ? "Analyze region" : "Analyze frame"
                        : selection ? "Analyze" : "Select object"}
                    </>
                  )}
                </Button>
              </div>

              {busyStage ? (
                <div className="mt-1.5 flex items-center justify-between gap-2 text-[10px] text-white/40">
                  <span className="truncate">{describeStage(busyProgress, busyStage)}</span>
                  {elapsed >= 1 ? <span className="font-mono tabular-nums opacity-70">{elapsed.toFixed(1)}s</span> : null}
                </div>
              ) : null}

              <details id="scale-mass-details" className="group mt-2 rounded-lg border border-white/[0.05] bg-white/[0.015]">
                <summary className="flex cursor-pointer list-none items-center gap-1.5 px-2.5 py-1.5 text-[10px] text-white/35 hover:text-white/60">
                  <Ruler className="size-3" /> Scale, reference object &amp; mass
                  <ChevronDown className="ml-auto size-3 transition-transform group-open:rotate-180" />
                </summary>
                <div className="grid grid-cols-2 gap-2 border-t border-white/[0.05] p-2.5">
                  <label className="space-y-1">
                    <span className="block text-[9px] uppercase tracking-wide text-white/35">px / metre</span>
                    <input
                      value={pixelsPerMeter}
                      onChange={(event) => {
                        setPixelsPerMeter(event.target.value);
                        if (result) clearAnalysis();
                      }}
                      inputMode="decimal"
                      placeholder="optional"
                      className="h-7 w-full rounded-lg border border-input bg-background/70 px-2 text-[11px] outline-none focus:border-primary/60"
                    />
                  </label>
                  <label className="space-y-1">
                    <span className="flex items-center gap-1 text-[9px] uppercase tracking-wide text-white/35">
                      <Weight className="size-3" /> mass kg
                    </span>
                    <input
                      value={massKg}
                      onChange={(event) => {
                        setMassKg(event.target.value);
                        if (result) clearAnalysis();
                      }}
                      inputMode="decimal"
                      placeholder="optional"
                      className="h-7 w-full rounded-lg border border-input bg-background/70 px-2 text-[11px] outline-none focus:border-primary/60"
                    />
                  </label>
                  <label className={`col-span-2 space-y-1 ${mode === "particles" ? "hidden" : ""}`}>
                    <span className="flex items-center gap-1 text-[9px] uppercase tracking-wide text-white/35">
                      <Target className="size-3" /> Reference object (the box wraps it tightly)
                    </span>
                    <select
                      value={sizeRefKey}
                      onChange={(event) => {
                        setSizeRefKey(event.target.value);
                        if (result) clearAnalysis();
                      }}
                      className="h-7 w-full rounded-lg border border-input bg-background/70 px-2 text-[11px] outline-none focus:border-primary/60"
                    >
                      <option value="">none — no size reference</option>
                      {standardObjects.map((object) => (
                        <option key={object.key} value={object.key}>
                          {object.key.replace(/_/g, " ")} · {object.mean_m < 1 ? `${(object.mean_m * 100).toFixed(1)} cm` : `${object.mean_m.toFixed(2)} m`}
                        </option>
                      ))}
                    </select>
                  </label>
                  <p className="col-span-2 text-[9.5px] leading-relaxed text-white/30">
                    Pick the standard object the box tightly wraps to unlock SI estimates with
                    uncertainties — no vision model needed. Blank values are never guessed:
                    mass-dependent momentum and energy stay indeterminate without a mass.
                  </p>
                </div>
              </details>

              {autoAppliedNote ? (
                <div className="mt-2 flex items-start justify-between gap-2 rounded-lg border border-white/15 bg-white/[0.05] px-2.5 py-1.5 text-[10px] leading-relaxed text-white/80">
                  <span className="inline-flex items-start gap-1.5">
                    <Sparkles className="mt-0.5 size-3 shrink-0" /> {autoAppliedNote}
                  </span>
                  <button type="button" onClick={() => setAutoAppliedNote(null)} className="shrink-0 opacity-60 hover:opacity-100" aria-label="Dismiss">
                    ×
                  </button>
                </div>
              ) : null}

              {contextError ? (
                <p className="mt-2 text-[10px] text-white/30">Scene estimate unavailable: {contextError}</p>
              ) : context ? (
                <details className="group mt-2 rounded-lg border border-white/[0.05] bg-white/[0.015]">
                  <summary className="flex cursor-pointer list-none items-center gap-1.5 px-2.5 py-1.5 text-[10px] text-white/45 hover:text-white/70">
                    <Sparkles className="size-3 shrink-0 text-primary" />
                    <span className="min-w-0 flex-1 leading-tight">
                      Scene estimate: {context.content_type.replace(/_/g, " ")} · suggests {context.suggested_mode}
                    </span>
                    <span className={cn("shrink-0 rounded-full border px-1.5 py-0.5 text-[9px]", confidenceTone(context.confidence_label))}>
                      {Math.round(context.confidence * 100)}%
                    </span>
                  </summary>
                  <div className="space-y-2 border-t border-white/[0.05] px-2.5 py-2 text-[10px] leading-relaxed text-white/45">
                    <p>{context.summary}</p>
                    <div className="flex flex-wrap gap-1.5">
                      {context.suggested_mode !== mode ? (
                        <button type="button" onClick={applySuggestedMode} className="rounded-md border border-white/[0.09] bg-white/[0.04] px-2 py-1 text-[10px] text-white/70 hover:text-white">
                          Use suggested mode
                        </button>
                      ) : null}
                      {!selection && context.suggested_bbox ? (
                        <button type="button" onClick={applySuggestedSelection} className="rounded-md border border-white/[0.09] bg-white/[0.04] px-2 py-1 text-[10px] text-white/70 hover:text-white">
                          Jump to suggested frame
                        </button>
                      ) : null}
                    </div>
                    {context.estimates.length > 0 ? (
                      <div className="space-y-1 border-t border-white/[0.05] pt-2">
                        <div className="text-[9px] uppercase tracking-wide text-white/25">Estimates, not measurements</div>
                        {context.estimates.slice(0, 4).map((estimate) => (
                          <div key={estimate.id} className="flex items-start justify-between gap-2">
                            <span className="min-w-0">
                              <span className="block truncate text-white/55">{estimate.label}</span>
                              {estimateValue(estimate) ? <span className="text-white/35">{estimateValue(estimate)}</span> : null}
                            </span>
                            <span className={cn("shrink-0 rounded-full border px-1.5 py-0.5 text-[8.5px] uppercase", confidenceTone(estimate.confidence_label))}>
                              {estimate.confidence_label}
                            </span>
                          </div>
                        ))}
                      </div>
                    ) : null}
                    <p className="text-[9px] text-white/25">Scene context only suggests modes and graph recipes; every plotted value is computed on CPU.</p>
                  </div>
                </details>
              ) : contextLoading ? (
                <div className="mt-2 flex items-center gap-1.5 text-[10px] text-white/30">
                  <Loader2 className="size-3 animate-spin" /> Estimating scene context…
                </div>
              ) : null}
            </div>
          </div>

          {/* LEFT: data panel with horizontal tabs */}
          <div className="flex min-h-[420px] flex-col overflow-hidden rounded-2xl border border-white/[0.07] bg-[#151518]/85 lg:order-1 lg:min-h-0">
            <div className="flex shrink-0 items-center gap-1 overflow-x-auto border-b border-white/[0.06] px-2 py-1.5">
              {result ? (
                resultTabs.map((tab) => {
                  const Icon = tab.icon;
                  const active = currentTab === tab.id;
                  return (
                    <button
                      key={tab.id}
                      type="button"
                      onClick={() => setActiveTab(tab.id)}
                      className={cn(
                        "inline-flex shrink-0 items-center gap-1.5 rounded-lg px-3 py-1.5 text-[11px] font-medium transition-colors",
                        active
                          ? "bg-white/[0.08] text-white"
                          : "text-white/40 hover:bg-white/[0.04] hover:text-white/75",
                      )}
                    >
                      <Icon className={cn("size-3.5", active ? "text-white/70" : "")} />
                      {tab.label}
                    </button>
                  );
                })
              ) : (
                <div className="flex items-center gap-1.5 px-2 py-1 text-[11px] font-medium text-white/60">
                  <SelectedModeIcon className="size-3.5 text-primary" /> {selectedMode.label} · ready to analyze
                </div>
              )}
              {result ? (
                <span className="ml-auto shrink-0 pr-2 text-[9.5px] text-white/25">
                  {result.source.width}×{result.source.height}
                </span>
              ) : null}
            </div>

            {error ? (
              <div className="mx-3 mt-2.5 flex shrink-0 items-start justify-between gap-2 rounded-xl border border-destructive/35 bg-destructive/10 px-3 py-2 text-[11px] text-rose-200">
                <span className="break-words">{error}</span>
                <button type="button" onClick={() => setError(null)} className="shrink-0 opacity-70 hover:opacity-100">×</button>
              </div>
            ) : null}

            <div className="scrollbar-thin min-h-0 flex-1 overflow-y-auto p-3.5">
              {!result ? (
                <div className="flex h-full flex-col justify-center">
                  {busyStage ? (
                    <div className="flex flex-col items-center justify-center py-14 text-center">
                      <div className="flex size-12 items-center justify-center rounded-2xl border border-primary/25 bg-primary/10 text-primary">
                        <Loader2 className="size-5 animate-spin" />
                      </div>
                      <div className="mt-3 text-[13px] font-medium text-white/85">{busyStage}</div>
                      <div className="mt-1 max-w-sm text-[11px] text-white/40">{describeStage(busyProgress, "Working on the video…")}</div>
                      {jobId ? <div className="mt-2 font-mono text-[9.5px] text-white/25">job {jobId.slice(0, 8)} · {elapsed.toFixed(1)}s</div> : null}
                    </div>
                  ) : (
                    <div className="mx-auto w-full max-w-md py-3">
                      <div className="text-[10px] font-semibold uppercase tracking-[0.14em] text-white/30">How it works</div>
                      <h2 className="mt-1.5 text-[17px] font-medium tracking-tight text-white">Three quick steps</h2>
                      <div className="mt-4 space-y-2.5">
                        {[
                          ["1", "Select the object", "Scrub the video on the right, then drag a box around the ball, plant or region."],
                          ["2", "Check the mode", "Motion, Growth, Colour, Particles or Light — auto-suggested when clear."],
                          ["3", "Press Analyze", "Numbers, fit quality and graphs appear here in seconds."],
                        ].map(([step, title, hint]) => (
                          <div key={step} className="flex items-start gap-3 rounded-xl border border-white/[0.05] bg-white/[0.02] px-3 py-2.5">
                            <span className="flex size-5 shrink-0 items-center justify-center rounded-full bg-white/[0.06] text-[10px] font-medium text-white/55">{step}</span>
                            <div>
                              <div className="text-[12px] font-medium text-white/80">{title}</div>
                              <div className="mt-0.5 text-[10.5px] leading-relaxed text-white/35">{hint}</div>
                            </div>
                          </div>
                        ))}
                      </div>
                      {selection ? (
                        <div className="mt-4 rounded-xl border border-emerald-400/20 bg-emerald-400/[0.06] px-3 py-2.5 text-[11px] text-emerald-200/85">
                          Object selected · {selection.w}×{selection.h}px at {selectionTime.toFixed(2)}s · mode {mode}. Press Analyze.
                        </div>
                      ) : (
                        <div className="mt-4 rounded-xl border border-dashed border-white/[0.09] px-3 py-2.5 text-[11px] text-white/35">
                          {mode === "particles"
                            ? "No box needed for Particles — press Analyze when ready."
                            : "Nothing selected yet. A confident scene suggestion is applied automatically, or drag a box on the video."}
                        </div>
                      )}
                      {context ? (
                        <div className="mt-3 rounded-xl border border-white/[0.06] bg-white/[0.02] p-3">
                          <div className="flex items-center justify-between gap-2">
                            <div className="flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-[0.12em] text-white/35">
                              <Sparkles className="size-3 text-primary" /> Scene estimate
                            </div>
                            <span className={cn("rounded-full border px-2 py-0.5 text-[9px]", confidenceTone(context.confidence_label))}>
                              {Math.round(context.confidence * 100)}% · {context.confidence_label}
                            </span>
                          </div>
                          <div className="mt-1.5 text-[12px] font-medium capitalize text-white/85">
                            {context.content_type.replace(/_/g, " ")}
                          </div>
                          <p className="mt-1 text-[10.5px] leading-relaxed text-white/40">{context.summary}</p>
                          {context.estimates.length > 0 ? (
                            <div className="mt-2 grid grid-cols-2 gap-1.5">
                              {context.estimates.slice(0, 4).map((estimate) => (
                                <div key={estimate.id} className="rounded-lg border border-white/[0.05] bg-black/20 px-2 py-1.5">
                                  <div className="truncate text-[9px] uppercase tracking-wide text-white/30">{estimate.label}</div>
                                  <div className="truncate text-[11px] text-white/70">{estimateValue(estimate) || "not identified"}</div>
                                </div>
                              ))}
                            </div>
                          ) : null}
                          <p className="mt-2 text-[9px] text-white/25">Advisory estimate only — never used as a measurement.</p>
                        </div>
                      ) : null}
                    </div>
                  )}
                </div>
              ) : currentTab === "summary" ? (
                <div className="space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <div className="text-[10px] font-semibold uppercase tracking-[0.14em] text-white/30">Key measurements</div>
                      <div className="mt-0.5 text-[10.5px] text-white/35">
                        {result.mode} · {result.tracking.tracked_frame_count} frames analyzed
                        {result.tracking.status !== "ok" ? (
                          <span
                            title="Some frames had low tracking confidence; coverage details are in the Details tab."
                            className="text-amber-200/70"
                          >
                            {` · ${result.tracking.status === "degraded" ? "partial coverage" : result.tracking.status}`}
                          </span>
                        ) : null}
                      </div>
                    </div>
                    <div className="flex items-center gap-1.5">
                      <span className="rounded-full border border-white/[0.07] bg-white/[0.03] px-2 py-0.5 text-[9.5px] text-white/45">
                        Computed locally on CPU
                      </span>
                      <button
                        type="button"
                        onClick={() => downloadResult("csv", result)}
                        className="rounded-md border border-white/[0.08] px-2 py-0.5 text-[9.5px] text-white/45 transition-colors hover:text-white"
                      >
                        CSV
                      </button>
                    </div>
                  </div>

                  <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
                    {orderedMeasurements.slice(0, 6).map((measurement) => (
                      <div
                        key={measurement.id}
                        className="rounded-xl border border-white/[0.06] bg-white/[0.025] px-3 py-2.5"
                        title={measurement.note ?? undefined}
                      >
                        <div className="truncate text-[9.5px] uppercase tracking-wide text-white/35">{measurement.label}</div>
                        <div className="mt-0.5 break-words text-[19px] font-semibold tabular-nums leading-tight text-white/90">
                          {metricValue(measurement.value)}
                        </div>
                        <div className="mt-0.5 truncate text-[9.5px] text-white/35">
                          {measurement.unit}
                          {measurement.uncertainty !== null ? ` · ±${metricValue(measurement.uncertainty)}` : ""}
                        </div>
                        {measurement.si && Number.isFinite(measurement.si.value) ? (
                          <div className="mt-0.5 truncate text-[10px] font-medium text-emerald-300/85">
                            ≈ {siValue(measurement.si.value)}
                            {measurement.si.sigma != null && Number.isFinite(measurement.si.sigma)
                              ? ` ± ${siValue(measurement.si.sigma)}`
                              : ""}{" "}
                            {measurement.si.unit}
                          </div>
                        ) : null}
                      </div>
                    ))}
                  </div>

                  {orderedMeasurements.length > 6 ? (
                    <details className="rounded-xl border border-white/[0.05] bg-white/[0.02] px-3 py-2 text-[10.5px] text-white/45">
                      <summary className="cursor-pointer select-none hover:text-white/70">More values ({orderedMeasurements.length - 6})</summary>
                      <div className="mt-2 space-y-1.5">
                        {orderedMeasurements.slice(6).map((measurement) => (
                          <div key={measurement.id} className="flex items-baseline justify-between gap-3">
                            <span>{measurement.label}</span>
                            <span className="font-mono tabular-nums text-white/80">
                              {metricValue(measurement.value)} {measurement.unit}
                            </span>
                          </div>
                        ))}
                      </div>
                    </details>
                  ) : null}

                  <SiEstimatesCard result={result} onOpenScale={openScaleDetails} />

                  {motionModel ? (
                    <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                      <div className="rounded-xl border border-white/[0.06] bg-white/[0.025] px-3 py-2">
                        <div className="text-[9px] uppercase tracking-wide text-white/30">Gravity fit</div>
                        <div className="mt-0.5 truncate text-[13px] font-medium tabular-nums text-white/85">
                          {motionModel.gravity_fit?.value !== undefined
                            ? `${formatNumber(motionModel.gravity_fit.value, 1)} ${motionModel.gravity_fit.unit ?? motionModel.acceleration_unit ?? "px/s²"}`
                            : "—"}
                        </div>
                      </div>
                      <div className="rounded-xl border border-white/[0.06] bg-white/[0.025] px-3 py-2" title="Restitution e = rebound speed ÷ impact speed, from fitted arcs or local pre/post impact speeds.">
                        <div className="text-[9px] uppercase tracking-wide text-white/30">Restitution</div>
                        <div className="mt-0.5 text-[13px] font-medium tabular-nums text-white/85">
                          {restitutionValue !== null ? formatNumber(restitutionValue, 3) : "—"}
                        </div>
                        <div className="mt-0.5 truncate text-[8.5px] text-white/30">
                          {motionModel.restitution_fit?.value !== undefined
                            ? `fit · ${motionModel.restitution_fit.count ?? 0} impact(s)`
                            : restitutionValue !== null
                              ? "kernel estimate"
                              : "needs clean bounces"}
                        </div>
                      </div>
                      <div className="rounded-xl border border-white/[0.06] bg-white/[0.025] px-3 py-2">
                        <div className="text-[9px] uppercase tracking-wide text-white/30">Credible arcs</div>
                        <div className="mt-0.5 text-[13px] font-medium tabular-nums text-white/85">{credibleArcs.length}</div>
                      </div>
                      <div className="rounded-xl border border-white/[0.06] bg-white/[0.025] px-3 py-2">
                        <div className="text-[9px] uppercase tracking-wide text-white/30">Graphs</div>
                        <div className="mt-0.5 text-[13px] font-medium tabular-nums text-white/85">{graphList.length}</div>
                      </div>
                    </div>
                  ) : null}

                  <div className="flex flex-wrap items-center gap-1.5">
                    <a
                      href={`/knowledge?analysis_id=${encodeURIComponent(result.analysis_id)}`}
                      className="rounded-full border border-white/[0.07] bg-white/[0.02] px-2.5 py-1 text-[10px] text-white/45 transition-colors hover:text-white"
                    >
                      Evidence &amp; claims
                    </a>
                    <button
                      type="button"
                      onClick={() => downloadResult("json", result)}
                      className="rounded-full border border-white/[0.07] bg-white/[0.02] px-2.5 py-1 text-[10px] text-white/45 transition-colors hover:text-white"
                    >
                      Download JSON
                    </button>
                    {savedResult ? (
                      <span className="inline-flex items-center gap-1 rounded-full border border-emerald-400/20 bg-emerald-400/[0.06] px-2.5 py-1 text-[10px] text-emerald-300/85">
                        <Check className="size-3" /> Saved — reopening from History skips re-analysis
                      </span>
                    ) : null}
                  </div>

                  {orderedMeasurements.some((item) => item.note) ? (
                    <details className="rounded-xl border border-white/[0.05] bg-white/[0.02] px-3 py-2 text-[10px] leading-relaxed text-white/40">
                      <summary className="cursor-pointer select-none hover:text-white/65">How to read these numbers</summary>
                      <div className="mt-2 space-y-1.5">
                        {orderedMeasurements.filter((item) => item.note).slice(0, 6).map((item) => (
                          <div key={item.id}>
                            <span className="text-white/65">{item.label}:</span> {item.note}
                          </div>
                        ))}
                      </div>
                    </details>
                  ) : null}
                </div>
              ) : currentTab === "graphs" ? (
                <div className="space-y-4">
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div>
                      <div className="text-[13px] font-medium tracking-tight text-white/90">Scientific graphs</div>
                      <p className="mt-0.5 text-[10px] leading-relaxed text-white/35">
                        Every point is computed from the track on CPU. Click a time-axis graph to seek the video.
                      </p>
                    </div>
                    <span className="rounded-full border border-white/[0.07] bg-white/[0.03] px-2 py-0.5 text-[9px] text-white/40">
                      {result.graph_selection?.graph_profile?.replace(/_/g, " ") || `${graphList.length} recipes`}
                    </span>
                  </div>

                  {featuredGraphs.length > 0 ? (
                    <div>
                      <div className="mb-2 text-[9.5px] font-medium uppercase tracking-[0.16em] text-white/30">
                        {result.mode === "motion" ? "Core Newtonian kinematics · v–t · a–t · v–s · a–s" : "Recommended graphs"}
                      </div>
                      <div className="space-y-3">
                        {featuredGraphs.map((graph) => (
                          <ScientificPlot
                            key={graph.recipe_id}
                            graph={graph}
                            height={result.mode === "motion" ? 245 : 250}
                            onSeek={seekForGraph(graph)}
                          />
                        ))}
                      </div>
                    </div>
                  ) : null}

                  {otherGraphs.length > 0 ? (
                    <div>
                      <div className="mb-2 text-[9.5px] font-medium uppercase tracking-[0.16em] text-white/30">
                        More graphs
                      </div>
                      <div className="mb-2.5 flex flex-wrap gap-1.5">
                        {otherGraphs.map((graph) => (
                          <button
                            key={graph.recipe_id}
                            type="button"
                            onClick={() => setActiveGraphRecipe(graph.recipe_id)}
                            className={cn(
                              "inline-flex items-center gap-1 rounded-full border px-2.5 py-1 text-[10px] transition-colors",
                              activeGraph?.recipe_id === graph.recipe_id
                                ? "border-white/35 bg-white/10 text-white/80"
                                : graph.status === "indeterminate"
                                  ? "border-transparent text-white/25 hover:bg-white/[0.04] hover:text-white/50"
                                  : "border-white/[0.06] text-white/50 hover:bg-white/[0.04] hover:text-white/85",
                            )}
                            title={graph.title}
                          >
                            {graph.recommended ? <span className="size-1.5 rounded-full bg-white" /> : null}
                            {graph.short_label}
                            {graph.status === "indeterminate" ? <span className="text-[8.5px] opacity-60">n/a</span> : null}
                          </button>
                        ))}
                      </div>
                      {activeGraph ? <ScientificPlot graph={activeGraph} height={300} onSeek={graphSeek} /> : null}
                    </div>
                  ) : null}
                </div>
              ) : currentTab === "physics" ? (
                <div className="space-y-3">
                  <div>
                    <div className="text-[13px] font-medium tracking-tight text-white/90">Newtonian physics model</div>
                    <p className="mt-0.5 text-[10px] leading-relaxed text-white/35">
                      Each free-flight arc is fit as y(t) = y₀ + v_y0·t + ½a_y t²; image y points down. Fit windows are clamped at impacts.
                    </p>
                  </div>

                  {motionModel ? (
                    <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                      <div className="rounded-xl border border-white/[0.06] bg-white/[0.025] px-3 py-2.5">
                        <div className="text-[9px] uppercase tracking-wide text-white/30">Fitted |a| free flight</div>
                        <div className="mt-0.5 text-[17px] font-semibold tabular-nums text-white/90">
                          {motionModel.gravity_fit?.value !== undefined
                            ? formatNumber(motionModel.gravity_fit.value, Math.abs(motionModel.gravity_fit.value) >= 100 ? 1 : 3)
                            : "—"}
                        </div>
                        <div className="mt-0.5 text-[9.5px] text-white/35">
                          {String(motionModel.gravity_fit?.unit ?? motionModel.acceleration_unit ?? "px/s²")}
                          {motionModel.gravity_fit?.r_squared_median !== undefined
                            ? ` · R² ${formatNumber(motionModel.gravity_fit.r_squared_median, 3)}`
                            : ""}
                        </div>
                        {gravitySi && Number.isFinite(gravitySi.value) ? (
                          <div className="mt-0.5 text-[10px] font-medium text-emerald-300/85">
                            ≈ {siValue(gravitySi.value)}
                            {gravitySi.sigma != null && Number.isFinite(gravitySi.sigma)
                              ? ` ± ${siValue(gravitySi.sigma)}`
                              : ""}{" "}
                            {gravitySi.unit}
                          </div>
                        ) : null}
                      </div>
                      <div className="rounded-xl border border-white/[0.06] bg-white/[0.025] px-3 py-2.5">
                        <div className="text-[9px] uppercase tracking-wide text-white/30">Credible arcs</div>
                        <div className="mt-0.5 text-[17px] font-semibold tabular-nums text-white/90">
                          {motionModel.gravity_fit?.arc_count ?? credibleArcs.length}
                        </div>
                        <div className="mt-0.5 text-[9.5px] text-white/35">{motionModel.bounce_times_s?.length ?? 0} impacts</div>
                      </div>
                      <div className="rounded-xl border border-white/[0.06] bg-white/[0.025] px-3 py-2.5">
                        <div className="text-[9px] uppercase tracking-wide text-white/30">Restitution</div>
                        <div className="mt-0.5 text-[17px] font-semibold tabular-nums text-white/90">
                          {motionModel.restitution_fit?.value !== undefined
                            ? formatNumber(motionModel.restitution_fit.value, 3)
                            : "—"}
                        </div>
                        <div className="mt-0.5 text-[9.5px] text-white/35">
                          {motionModel.restitution_fit?.count ? `${motionModel.restitution_fit.count} impact(s)` : "needs 2 credible arcs"}
                        </div>
                      </div>
                      <div className="rounded-xl border border-white/[0.06] bg-white/[0.025] px-3 py-2.5">
                        <div className="text-[9px] uppercase tracking-wide text-white/30">Spike repair</div>
                        <div className="mt-0.5 text-[15px] font-medium tabular-nums text-white/85">
                          {Number(motionModel.outlier_cleaning?.repaired_count ?? 0)} fixed
                        </div>
                        <div className="mt-0.5 text-[9.5px] leading-snug text-white/35">
                          v window {String(motionModel.smoothing?.velocity_window_samples ?? "—")} · a window{" "}
                          {String(motionModel.smoothing?.acceleration_window_samples ?? "—")}
                        </div>
                      </div>
                    </div>
                  ) : null}

                  {dampingRatio || qualityFactor || energyPerCycle ? (
                    <div className="space-y-2">
                      <div className="text-[13px] font-medium tracking-tight text-white/90">Damping (damped-sinusoid global fit)</div>
                      <div className="grid grid-cols-3 gap-2">
                        {([
                          { title: "Damping ratio ζ", m: dampingRatio, digits: 3 },
                          { title: "Quality factor Q", m: qualityFactor, digits: 2 },
                          { title: "Energy kept / cycle", m: energyPerCycle, digits: 3 },
                        ] as const).map(({ title, m, digits }) => (
                          <div key={title} className="rounded-xl border border-white/[0.06] bg-white/[0.025] px-3 py-2.5">
                            <div className="text-[9px] uppercase tracking-wide text-white/30">{title}</div>
                            <div className="mt-0.5 text-[17px] font-semibold tabular-nums text-white/90">
                              {m?.value != null && Number.isFinite(m.value) ? formatNumber(m.value, digits) : "—"}
                              {m?.value != null && m.uncertainty != null && Number.isFinite(m.uncertainty)
                                ? ` ± ${formatNumber(m.uncertainty, Math.max(1, digits - 1))}`
                                : ""}
                            </div>
                            <div className="mt-0.5 text-[9.5px] text-white/35">{m?.unit ?? "ratio"}</div>
                          </div>
                        ))}
                      </div>
                      {bounceDecay?.value != null ? (
                        <p className="text-[9.5px] leading-relaxed text-white/35">
                          Independent height-route cross-check: median h′/h = {formatNumber(bounceDecay.value, 3)}
                          {bounceDecay.uncertainty != null ? ` ± ${formatNumber(bounceDecay.uncertainty, 3)}` : ""} per bounce
                          (≈ e² of the pooled restitution).
                        </p>
                      ) : null}
                    </div>
                  ) : null}

                  {restitutionRows.rows.length > 0 ? (
                    <div className="overflow-x-auto rounded-xl border border-white/[0.06] bg-[#101013]">
                      <table className="w-full min-w-[440px] text-left text-[10.5px]">
                        <thead className="border-b border-white/[0.06] text-[9px] uppercase tracking-wider text-white/30">
                          <tr>
                            <th className="px-2.5 py-2 font-medium">Impact</th>
                            <th className="px-2.5 py-2 font-medium">Time</th>
                            <th className="px-2.5 py-2 font-medium">v before</th>
                            <th className="px-2.5 py-2 font-medium">v after</th>
                            <th className="px-2.5 py-2 font-medium">ratio</th>
                          </tr>
                        </thead>
                        <tbody>
                          {restitutionRows.rows.map((row, index) => (
                            <tr key={`${row.t}-${index}`} className="border-b border-white/[0.04] last:border-0">
                              <td className="px-2.5 py-1.5 font-mono text-white/55">{row.label || `#${index + 1}`}</td>
                              <td className="px-2.5 py-1.5 font-mono text-white/50">{row.t.toFixed(2)} s</td>
                              <td className="px-2.5 py-1.5 font-mono text-white/65">{formatNumber(row.before, 1)}</td>
                              <td className="px-2.5 py-1.5 font-mono text-white/65">{formatNumber(row.after, 1)}</td>
                              <td className="px-2.5 py-1.5 font-mono text-white/85">
                                {row.before !== 0 ? formatNumber(Math.abs(row.after / row.before), 3) : "—"}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                      {restitutionRows.pairs.length > 0 ? (
                        <p className="px-2.5 py-2 text-[9.5px] text-white/35">
                          Apex height pairs (h → h′):{" "}
                          {restitutionRows.pairs.map((pair, index) => (
                            <span key={index} className="font-mono text-white/55">
                              {index > 0 ? " · " : ""}
                              {pair[0].toFixed(0)}→{pair[1].toFixed(0)} ({(pair[1] / pair[0]).toFixed(3)})
                            </span>
                          ))}
                        </p>
                      ) : null}
                    </div>
                  ) : null}

                  {credibleArcs.length > 0 ? (
                    <div className="overflow-x-auto rounded-xl border border-white/[0.06] bg-[#101013]">
                      <table className="w-full min-w-[560px] text-left text-[10.5px]">
                        <thead className="border-b border-white/[0.06] text-[9px] uppercase tracking-wider text-white/30">
                          <tr>
                            <th className="px-2.5 py-2 font-medium">Arc</th>
                            <th className="px-2.5 py-2 font-medium">Flight window</th>
                            <th className="px-2.5 py-2 font-medium">|a_y| fit</th>
                            <th className="px-2.5 py-2 font-medium">R²</th>
                            <th className="px-2.5 py-2 font-medium">Horizontal v</th>
                            <th className="px-2.5 py-2 font-medium">RMS</th>
                          </tr>
                        </thead>
                        <tbody>
                          {credibleArcs.slice(0, 12).map((arc) => (
                            <tr key={arc.arc_index} className="border-b border-white/[0.04] last:border-0">
                              <td className="px-2.5 py-1.5 font-mono text-white/55">#{arc.arc_index}</td>
                              <td className="px-2.5 py-1.5 font-mono text-white/50">
                                {arc.start_time_s.toFixed(2)}–{arc.end_time_s.toFixed(2)} s
                              </td>
                              <td className="px-2.5 py-1.5 font-mono text-white/85">
                                {formatNumber(arc.gravity_magnitude, 1)} {arc.acceleration_unit}
                              </td>
                              <td className="px-2.5 py-1.5 font-mono text-emerald-300/80">{formatNumber(arc.r_squared_y, 3)}</td>
                              <td className="px-2.5 py-1.5 font-mono text-white/50">
                                {formatNumber(arc.velocity_x_mean, 1)} {arc.speed_unit}
                              </td>
                              <td className="px-2.5 py-1.5 font-mono text-white/40">
                                {formatNumber(arc.residual_rms, 2)} {motionModel?.length_unit ?? ""}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  ) : oscillationModel ? (
                    <div className="rounded-xl border border-white/[0.06] bg-[#101013] px-3 py-2.5 text-[11px] text-white/55">
                      Periodic motion detected — ballistic arcs were skipped. Dominant sinusoid period{" "}
                      {oscillationModel.period !== undefined ? `${formatNumber(Number(oscillationModel.period), 3)} s` : "unresolved"}
                      {oscillationModel.r_squared !== undefined
                        ? ` · fit R² ${formatNumber(Number(oscillationModel.r_squared), 3)}`
                        : ""}
                      .
                    </div>
                  ) : (
                    <div className="rounded-xl border border-dashed border-white/[0.07] bg-white/[0.02] px-3 py-3 text-[11px] leading-relaxed text-white/40">
                      No credible free-flight arc was resolved yet. For a bouncing ball, record a clip with at least one visible impact and free flight.
                    </div>
                  )}

                  {motionModel ? (
                    <p className="text-[9.5px] leading-relaxed text-white/25">
                      Frame: {motionModel.coordinate_frame === "planar_calibrated" ? "calibrated planar" : "image pixels"} ·{" "}
                      {String(motionModel.algorithm_version ?? "metron_kinematics.v1")}
                    </p>
                  ) : null}
                </div>
              ) : currentTab === "world" && result.world3d ? (
                <World3DViewer payload={result.world3d} height={430} analysisId={result.analysis_id} />
              ) : (
                <div className="space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <div className="text-[13px] font-medium tracking-tight text-white/90">Method &amp; limits</div>
                      <div className="mt-0.5 text-[10px] text-white/35">
                        {result.analysis_id} · revision data saved locally
                      </div>
                    </div>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => downloadResult("json", result)}
                        className="inline-flex items-center gap-1 rounded-md border border-white/[0.08] px-2 py-1 text-[10px] text-white/50 transition-colors hover:text-white"
                      >
                        <Download className="size-3" /> JSON
                      </button>
                      <button
                        type="button"
                        onClick={() => downloadResult("csv", result)}
                        className="rounded-md border border-white/[0.08] px-2 py-1 text-[10px] text-white/50 transition-colors hover:text-white"
                      >
                        CSV
                      </button>
                    </div>
                  </div>

                  <div className="grid gap-3 sm:grid-cols-2">
                    <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-3">
                      <div className="mb-1.5 text-[9.5px] font-semibold uppercase tracking-wide text-white/40">Limitations</div>
                      <ul className="list-disc space-y-1 pl-4 text-[10.5px] leading-relaxed text-white/45">
                        {result.limitations.slice(0, 10).map((item) => (
                          <li key={item}>{item}</li>
                        ))}
                      </ul>
                    </div>
                    <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-3">
                      <div className="mb-1.5 text-[9.5px] font-semibold uppercase tracking-wide text-white/40">Warnings</div>
                      {result.warnings.length > 0 ? (
                        <ul className="list-disc space-y-1 pl-4 text-[10.5px] leading-relaxed text-amber-200/80">
                          {result.warnings.slice(0, 10).map((item, index) => (
                            <li key={`${item}-${index}`}>{item}</li>
                          ))}
                        </ul>
                      ) : (
                        <p className="text-[10.5px] text-white/35">None — tracking and fitting were clean.</p>
                      )}
                    </div>
                  </div>

                  <details className="rounded-xl border border-white/[0.06] bg-white/[0.02] px-3 py-2 text-[10px] text-white/40">
                    <summary className="cursor-pointer select-none hover:text-white/65">Raw result JSON</summary>
                    <pre className="scrollbar-thin mt-2 max-h-64 overflow-auto rounded-lg border border-white/[0.06] bg-black/30 p-3 font-mono text-[9.5px] leading-relaxed">
                      {JSON.stringify(result, null, 2)}
                    </pre>
                  </details>

                  <div className="text-[10px] leading-relaxed text-white/30">
                    Tracking: {result.tracking.provider} · {result.tracking.tracked_frame_count}/
                    {result.tracking.sampled_frame_count ?? result.tracking.frame_count} frames
                    {result.tracking.frame_stride && result.tracking.frame_stride > 1 ? ` · stride 1/${result.tracking.frame_stride}` : ""}
                    {result.tracking.start_time_s && result.tracking.start_time_s > 0 ? ` · from ${result.tracking.start_time_s.toFixed(2)}s` : ""}
                    {result.tracking.stop_reason && result.tracking.stop_reason !== "end_of_video"
                      ? ` · ${result.tracking.stop_reason.replace(/_/g, " ")}`
                      : ""}
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}
