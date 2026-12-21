"use client";

import React, { Suspense, useEffect, useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import {
  Upload,
  Play,
  Film,
  SlidersHorizontal,
  Loader2,
  CheckCircle2,
  AlertTriangle,
  ArrowRight,
  RefreshCw,
} from "lucide-react";
import { api } from "@/lib/api";
import type { JobRecord, Measurement, VideoRecord, WorldEnvelope } from "@/lib/types";
import { formatBytes, formatDuration } from "@/lib/utils";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";

const PRESETS = [
  { id: "motion_tracking", label: "Motion Tracking", desc: "Track object centroid, velocity & acceleration" },
  { id: "pendulum", label: "Pendulum / Oscillation", desc: "Measure period, amplitude & damping" },
  { id: "projectile", label: "Projectile Kinematics", desc: "Fit parabolic trajectory & launch speed" },
  { id: "color_intensity", label: "Color / Intensity", desc: "Track RGB & luminance changes over time" },
  { id: "particle_count", label: "Particle Tracking", desc: "Detect and count moving particles" },
];

function formatValue(val: number[] | null | undefined): string {
  if (!val || val.length === 0) return "—";
  if (val.length === 1) return Number.isFinite(val[0]) ? val[0].toPrecision(4) : "—";
  return `[${val.map((v) => (Number.isFinite(v) ? v.toPrecision(3) : "—")).join(", ")}]`;
}

function VideoLabContent() {
  const searchParams = useSearchParams();
  const initialVideoId = searchParams.get("video_id") || "";

  const [videos, setVideos] = useState<VideoRecord[]>([]);
  const [selectedVideoId, setSelectedVideoId] = useState<string>(initialVideoId);
  const [loadingVideos, setLoadingVideos] = useState(true);

  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const [preset, setPreset] = useState("motion_tracking");
  const [pixelsPerMeter, setPixelsPerMeter] = useState("500");
  const [frameStride, setFrameStride] = useState("1");
  const [roiEnabled, setRoiEnabled] = useState(false);
  const [roiX, setRoiX] = useState("0");
  const [roiY, setRoiY] = useState("0");
  const [roiW, setRoiW] = useState("640");
  const [roiH, setRoiH] = useState("480");

  const [running, setRunning] = useState(false);
  const [job, setJob] = useState<JobRecord | null>(null);
  const [runError, setRunError] = useState<string | null>(null);
  const [worldResult, setWorldResult] = useState<WorldEnvelope | null>(null);

  const loadVideos = async () => {
    setLoadingVideos(true);
    try {
      const data = await api<{ videos?: VideoRecord[] } | VideoRecord[]>("/videos");
      const list = Array.isArray(data) ? data : data.videos || [];
      setVideos(list);
      if (!selectedVideoId && list.length > 0) {
        setSelectedVideoId(list[0].video_id);
      }
    } catch {
      setVideos([]);
    } finally {
      setLoadingVideos(false);
    }
  };

  useEffect(() => {
    void loadVideos();
  }, []);

  useEffect(() => {
    if (initialVideoId) setSelectedVideoId(initialVideoId);
  }, [initialVideoId]);

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    setUploadError(null);
    try {
      const formData = new FormData();
      formData.append("file", file);
      const uploaded = await api<VideoRecord>("/videos", { method: "POST", formData });
      await loadVideos();
      if (uploaded?.video_id) {
        setSelectedVideoId(uploaded.video_id);
      }
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setUploading(false);
      e.target.value = "";
    }
  };

  const pollJob = async (jobId: string) => {
    for (let attempt = 0; attempt < 90; attempt += 1) {
      const current = await api<JobRecord>(`/jobs/${jobId}`);
      setJob(current);
      if (current.status === "succeeded") {
        const analysisId =
          typeof current.result?.analysis_id === "string" ? current.result.analysis_id : null;
        if (analysisId) {
          try {
            const world = await api<WorldEnvelope>(`/worlds/${analysisId}`);
            setWorldResult(world);
          } catch {
            // fallback to job result if world endpoint isn't populated
          }
        }
        return;
      }
      if (current.status === "failed") {
        setRunError(current.error?.message || "Analysis job failed");
        return;
      }
      await new Promise((resolve) => setTimeout(resolve, 1000));
    }
    setRunError("Job polling timed out. Check the Analysis page for status.");
  };

  const handleRunAnalysis = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedVideoId) {
      setRunError("Select or upload a video first.");
      return;
    }
    setRunning(true);
    setRunError(null);
    setJob(null);
    setWorldResult(null);

    const payload: Record<string, unknown> = {
      video_id: selectedVideoId,
      preset,
      calibration: {
        pixels_per_meter: Number(pixelsPerMeter) || 500,
      },
      frame_stride: Math.max(1, Number(frameStride) || 1),
    };

    if (roiEnabled) {
      payload.roi = {
        x: Number(roiX) || 0,
        y: Number(roiY) || 0,
        width: Number(roiW) || 640,
        height: Number(roiH) || 480,
      };
    }

    try {
      const created = await api<JobRecord>("/jobs", {
        method: "POST",
        body: { kind: "video_analysis", ...payload },
      });
      setJob(created);
      if (created.id) {
        await pollJob(created.id);
      }
    } catch (err) {
      setRunError(err instanceof Error ? err.message : "Failed to start analysis");
    } finally {
      setRunning(false);
    }
  };

  const selectedVideo = videos.find((v) => v.video_id === selectedVideoId) || null;
  const measurements: Measurement[] = worldResult?.world_model?.measurements || [];

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between border-b border-border pb-4">
        <div>
          <div className="flex items-center gap-2">
            <Badge variant="signal">Video Lab</Badge>
            <span className="text-xs text-muted-foreground font-mono">POST /videos → POST /jobs</span>
          </div>
          <h1 className="mt-1.5 text-2xl font-semibold tracking-tight">Upload &amp; Measure Video</h1>
          <p className="text-sm text-muted-foreground">
            Upload a clip, set spatial calibration and region of interest, and run the metrology pipeline.
          </p>
        </div>
        <Button variant="outline" size="sm" onClick={() => void loadVideos()} disabled={loadingVideos}>
          <RefreshCw className={`h-3.5 w-3.5 ${loadingVideos ? "animate-spin" : ""}`} />
          Refresh Clips
        </Button>
      </div>

      <div className="grid gap-6 lg:grid-cols-12">
        <div className="space-y-6 lg:col-span-5">
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2 text-base">
                <Upload className="h-4 w-4 text-signal" />
                1. Source Video
              </CardTitle>
              <CardDescription>Upload a new clip or choose an existing video from storage.</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <label className="flex flex-col items-center justify-center rounded-lg border border-dashed border-border bg-muted/30 px-4 py-6 text-center hover:border-signal/60 hover:bg-muted/50 transition-colors cursor-pointer">
                <Film className="h-6 w-6 text-signal mb-2" />
                <span className="text-sm font-medium">
                  {uploading ? "Uploading video…" : "Click to upload MP4, MOV, or AVI"}
                </span>
                <span className="text-xs text-muted-foreground mt-1">Sent directly to POST /videos</span>
                <input
                  type="file"
                  accept="video/*"
                  onChange={handleUpload}
                  disabled={uploading}
                  className="hidden"
                />
              </label>

              {uploadError && (
                <div className="rounded-md border border-destructive/40 bg-destructive/10 p-2.5 text-xs text-destructive">
                  {uploadError}
                </div>
              )}

              <div className="space-y-1.5">
                <Label htmlFor="video-select">Selected Video</Label>
                <select
                  id="video-select"
                  value={selectedVideoId}
                  onChange={(e) => setSelectedVideoId(e.target.value)}
                  className="flex h-9 w-full rounded-md border border-input bg-background px-3 py-1 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                >
                  {videos.length === 0 ? (
                    <option value="">No videos uploaded yet</option>
                  ) : (
                    videos.map((v) => (
                      <option key={v.video_id} value={v.video_id}>
                        {v.original_filename} ({formatBytes(v.size_bytes)})
                      </option>
                    ))
                  )}
                </select>
              </div>

              {selectedVideo && (
                <div className="grid grid-cols-3 gap-2 rounded-md border border-border bg-muted/30 p-3 text-xs">
                  <div>
                    <div className="text-muted-foreground">Resolution</div>
                    <div className="font-mono font-medium">
                      {selectedVideo.width && selectedVideo.height
                        ? `${selectedVideo.width}×${selectedVideo.height}`
                        : "—"}
                    </div>
                  </div>
                  <div>
                    <div className="text-muted-foreground">FPS</div>
                    <div className="font-mono font-medium">
                      {selectedVideo.fps ? selectedVideo.fps.toFixed(1) : "—"}
                    </div>
                  </div>
                  <div>
                    <div className="text-muted-foreground">Duration</div>
                    <div className="font-mono font-medium">{formatDuration(selectedVideo.duration_s)}</div>
                  </div>
                </div>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2 text-base">
                <SlidersHorizontal className="h-4 w-4 text-signal" />
                2. Calibration &amp; Pipeline
              </CardTitle>
              <CardDescription>Configure measurement preset and physical scale.</CardDescription>
            </CardHeader>
            <CardContent>
              <form onSubmit={handleRunAnalysis} className="space-y-4">
                <div className="space-y-1.5">
                  <Label htmlFor="preset-select">Measurement Preset</Label>
                  <select
                    id="preset-select"
                    value={preset}
                    onChange={(e) => setPreset(e.target.value)}
                    className="flex h-9 w-full rounded-md border border-input bg-background px-3 py-1 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                  >
                    {PRESETS.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.label}
                      </option>
                    ))}
                  </select>
                  <p className="text-xs text-muted-foreground">
                    {PRESETS.find((p) => p.id === preset)?.desc}
                  </p>
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <div className="space-y-1.5">
                    <Label htmlFor="ppm-input">Scale (px / meter)</Label>
                    <Input
                      id="ppm-input"
                      type="number"
                      min="1"
                      step="any"
                      value={pixelsPerMeter}
                      onChange={(e) => setPixelsPerMeter(e.target.value)}
                    />
                  </div>
                  <div className="space-y-1.5">
                    <Label htmlFor="stride-input">Frame Stride</Label>
                    <Input
                      id="stride-input"
                      type="number"
                      min="1"
                      step="1"
                      value={frameStride}
                      onChange={(e) => setFrameStride(e.target.value)}
                    />
                  </div>
                </div>

                <div className="space-y-2 pt-1">
                  <label className="flex items-center gap-2 text-xs font-medium cursor-pointer">
                    <input
                      type="checkbox"
                      checked={roiEnabled}
                      onChange={(e) => setRoiEnabled(e.target.checked)}
                      className="rounded border-input accent-signal"
                    />
                    Restrict to Region of Interest (ROI)
                  </label>

                  {roiEnabled && (
                    <div className="grid grid-cols-4 gap-2">
                      <div>
                        <Label htmlFor="roi-x">X</Label>
                        <Input id="roi-x" type="number" value={roiX} onChange={(e) => setRoiX(e.target.value)} />
                      </div>
                      <div>
                        <Label htmlFor="roi-y">Y</Label>
                        <Input id="roi-y" type="number" value={roiY} onChange={(e) => setRoiY(e.target.value)} />
                      </div>
                      <div>
                        <Label htmlFor="roi-w">Width</Label>
                        <Input id="roi-w" type="number" value={roiW} onChange={(e) => setRoiW(e.target.value)} />
                      </div>
                      <div>
                        <Label htmlFor="roi-h">Height</Label>
                        <Input id="roi-h" type="number" value={roiH} onChange={(e) => setRoiH(e.target.value)} />
                      </div>
                    </div>
                  )}
                </div>

                <Button type="submit" variant="signal" className="w-full" disabled={running || !selectedVideoId}>
                  {running ? (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" />
                      Running Pipeline…
                    </>
                  ) : (
                    <>
                      <Play className="h-4 w-4" />
                      Run Video Analysis
                    </>
                  )}
                </Button>
              </form>
            </CardContent>
          </Card>
        </div>

        <div className="space-y-6 lg:col-span-7">
          <Card>
            <CardHeader className="flex flex-row items-center justify-between space-y-0">
              <div>
                <CardTitle className="text-base">Pipeline Execution &amp; Measurements</CardTitle>
                <CardDescription>Live job status and evidence-backed output quantities.</CardDescription>
              </div>
              {job?.status && (
                <Badge
                  variant={
                    job.status === "succeeded"
                      ? "success"
                      : job.status === "failed"
                        ? "destructive"
                        : "signal"
                  }
                >
                  {job.status}
                </Badge>
              )}
            </CardHeader>
            <CardContent className="space-y-4">
              {runError && (
                <div className="flex items-start gap-2 rounded-md border border-destructive/40 bg-destructive/10 p-3 text-xs text-destructive">
                  <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" />
                  <span>{runError}</span>
                </div>
              )}

              {!job && !runError && (
                <div className="rounded-lg border border-dashed border-border p-10 text-center text-sm text-muted-foreground">
                  Select a video and click <strong>Run Video Analysis</strong> to compute physical measurements.
                </div>
              )}

              {job && (
                <div className="grid gap-3 sm:grid-cols-3 text-xs">
                  <div className="rounded-md border border-border bg-muted/30 p-3">
                    <div className="text-muted-foreground">Job ID</div>
                    <div className="mt-1 font-mono truncate">{job.id}</div>
                  </div>
                  <div className="rounded-md border border-border bg-muted/30 p-3">
                    <div className="text-muted-foreground">Kind</div>
                    <div className="mt-1 font-mono">{job.kind}</div>
                  </div>
                  <div className="rounded-md border border-border bg-muted/30 p-3">
                    <div className="text-muted-foreground">Warnings</div>
                    <div className="mt-1 font-mono">{job.warnings?.length || 0}</div>
                  </div>
                </div>
              )}

              {measurements.length > 0 && (
                <div className="space-y-3">
                  <div className="flex items-center justify-between">
                    <h4 className="text-sm font-medium flex items-center gap-1.5">
                      <CheckCircle2 className="h-4 w-4 text-success" />
                      Measured Quantities ({measurements.length})
                    </h4>
                    {worldResult?.analysis_id && (
                      <Link
                        href={`/analysis?id=${encodeURIComponent(worldResult.analysis_id)}`}
                        className="text-xs font-medium text-signal hover:underline inline-flex items-center gap-1"
                      >
                        Open Full Analysis <ArrowRight className="h-3 w-3" />
                      </Link>
                    )}
                  </div>
                  <div className="overflow-x-auto rounded-md border border-border">
                    <table className="w-full text-left text-xs">
                      <thead className="border-b border-border bg-muted/50 text-muted-foreground">
                        <tr>
                          <th className="px-3 py-2 font-medium">Quantity</th>
                          <th className="px-3 py-2 font-medium">Value</th>
                          <th className="px-3 py-2 font-medium">Uncertainty</th>
                          <th className="px-3 py-2 font-medium">Unit</th>
                          <th className="px-3 py-2 font-medium">Method</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-border">
                        {measurements.map((m) => (
                          <tr key={m.id} className="hover:bg-muted/20">
                            <td className="px-3 py-2 font-medium">{m.quantity}</td>
                            <td className="px-3 py-2 font-mono">{formatValue(m.value)}</td>
                            <td className="px-3 py-2 font-mono text-muted-foreground">
                              {m.uncertainty ? `± ${formatValue(m.uncertainty)}` : "—"}
                            </td>
                            <td className="px-3 py-2 font-mono">{m.unit || "—"}</td>
                            <td className="px-3 py-2 text-muted-foreground">{m.method || "—"}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  );
}

export default function VideoLabPage() {
  return (
    <Suspense fallback={<div className="text-sm text-muted-foreground">Loading Video Lab…</div>}>
      <VideoLabContent />
    </Suspense>
  );
}
