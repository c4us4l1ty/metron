"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { Film, Music, Upload, RefreshCw, Search, ArrowRight, AlertCircle } from "lucide-react";
import { api } from "@/lib/api";
import type { AudioRecord, VideoRecord } from "@/lib/types";
import { formatBytes, formatDuration, formatTimestamp } from "@/lib/utils";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";

export default function MediaPage() {
  const [videos, setVideos] = useState<VideoRecord[]>([]);
  const [audios, setAudios] = useState<AudioRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [uploadingVideo, setUploadingVideo] = useState(false);
  const [uploadingAudio, setUploadingAudio] = useState(false);

  const loadMedia = async () => {
    setLoading(true);
    setError(null);
    try {
      const [vRes, aRes] = await Promise.all([
        api<{ videos?: VideoRecord[] } | VideoRecord[]>("/videos"),
        api<{ audios?: AudioRecord[] } | AudioRecord[]>("/audio").catch(() => []),
      ]);
      setVideos(Array.isArray(vRes) ? vRes : vRes.videos || []);
      setAudios(Array.isArray(aRes) ? aRes : aRes.audios || []);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load media library");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadMedia();
  }, []);

  const handleVideoUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadingVideo(true);
    setError(null);
    try {
      const formData = new FormData();
      formData.append("file", file);
      await api("/videos", { method: "POST", formData });
      await loadMedia();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Video upload failed");
    } finally {
      setUploadingVideo(false);
      e.target.value = "";
    }
  };

  const handleAudioUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadingAudio(true);
    setError(null);
    try {
      const formData = new FormData();
      formData.append("file", file);
      await api("/audio", { method: "POST", formData });
      await loadMedia();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Audio upload failed");
    } finally {
      setUploadingAudio(false);
      e.target.value = "";
    }
  };

  const normalized = query.trim().toLowerCase();
  const filteredVideos = videos.filter((v) =>
    !normalized ? true : v.original_filename.toLowerCase().includes(normalized) || v.video_id.toLowerCase().includes(normalized),
  );
  const filteredAudios = audios.filter((a) =>
    !normalized ? true : a.original_filename.toLowerCase().includes(normalized) || a.audio_id.toLowerCase().includes(normalized),
  );

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between border-b border-border pb-4">
        <div>
          <div className="flex items-center gap-2">
            <Badge variant="signal">Media Library</Badge>
            <span className="text-xs text-muted-foreground font-mono">GET /videos · GET /audio</span>
          </div>
          <h1 className="mt-1.5 text-2xl font-semibold tracking-tight">Uploaded Media Assets</h1>
          <p className="text-sm text-muted-foreground">
            Manage video and audio recordings stored on your Metron backend and launch them in Video Lab.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <label className="inline-flex h-8 items-center gap-1.5 rounded-md bg-signal px-3 text-xs font-semibold text-slate-950 hover:opacity-90 cursor-pointer">
            <Upload className="h-3.5 w-3.5" />
            {uploadingVideo ? "Uploading…" : "Upload Video"}
            <input type="file" accept="video/*" onChange={handleVideoUpload} disabled={uploadingVideo} className="hidden" />
          </label>
          <label className="inline-flex h-8 items-center gap-1.5 rounded-md border border-border bg-transparent px-3 text-xs font-medium hover:bg-accent cursor-pointer">
            <Upload className="h-3.5 w-3.5" />
            {uploadingAudio ? "Uploading…" : "Upload Audio"}
            <input type="file" accept="audio/*" onChange={handleAudioUpload} disabled={uploadingAudio} className="hidden" />
          </label>
          <Button variant="outline" size="sm" onClick={() => void loadMedia()} disabled={loading}>
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </Button>
        </div>
      </div>

      <div className="relative max-w-sm">
        <Search className="absolute left-3 top-2.5 h-4 w-4 text-muted-foreground" />
        <Input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Filter by filename or ID…"
          className="pl-9"
        />
      </div>

      {error && (
        <div className="flex items-start gap-2 rounded-md border border-warning/40 bg-warning/10 p-3 text-xs text-warning">
          <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
          <span>{error}</span>
        </div>
      )}

      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-base">
            <Film className="h-4 w-4 text-signal" />
            Videos ({filteredVideos.length})
          </CardTitle>
          <CardDescription>Click Analyze to open any clip directly in Video Lab.</CardDescription>
        </CardHeader>
        <CardContent>
          {filteredVideos.length === 0 ? (
            <div className="rounded-md border border-dashed border-border p-8 text-center text-xs text-muted-foreground">
              {loading ? "Loading videos…" : "No videos found."}
            </div>
          ) : (
            <div className="overflow-x-auto rounded-md border border-border">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-border bg-muted/50 text-muted-foreground">
                  <tr>
                    <th className="px-3 py-2 font-medium">Filename</th>
                    <th className="px-3 py-2 font-medium">Resolution</th>
                    <th className="px-3 py-2 font-medium">FPS</th>
                    <th className="px-3 py-2 font-medium">Duration</th>
                    <th className="px-3 py-2 font-medium">Size</th>
                    <th className="px-3 py-2 font-medium">Uploaded</th>
                    <th className="px-3 py-2 font-medium text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border">
                  {filteredVideos.map((v) => (
                    <tr key={v.video_id} className="hover:bg-muted/20">
                      <td className="px-3 py-2.5">
                        <div className="font-medium">{v.original_filename}</div>
                        <div className="font-mono text-[11px] text-muted-foreground">{v.video_id}</div>
                      </td>
                      <td className="px-3 py-2.5 font-mono">
                        {v.width && v.height ? `${v.width}×${v.height}` : "—"}
                      </td>
                      <td className="px-3 py-2.5 font-mono">{v.fps ? v.fps.toFixed(1) : "—"}</td>
                      <td className="px-3 py-2.5 font-mono">{formatDuration(v.duration_s)}</td>
                      <td className="px-3 py-2.5 font-mono">{formatBytes(v.size_bytes)}</td>
                      <td className="px-3 py-2.5 text-muted-foreground">{formatTimestamp(v.uploaded_at)}</td>
                      <td className="px-3 py-2.5 text-right">
                        <Link
                          href={`/lab?video_id=${encodeURIComponent(v.video_id)}`}
                          className="inline-flex items-center gap-1 text-xs font-medium text-signal hover:underline"
                        >
                          Analyze <ArrowRight className="h-3 w-3" />
                        </Link>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-base">
            <Music className="h-4 w-4 text-signal" />
            Audio Streams ({filteredAudios.length})
          </CardTitle>
          <CardDescription>Acoustic and sensor audio tracks registered with the backend.</CardDescription>
        </CardHeader>
        <CardContent>
          {filteredAudios.length === 0 ? (
            <div className="rounded-md border border-dashed border-border p-8 text-center text-xs text-muted-foreground">
              {loading ? "Loading audio…" : "No audio files uploaded."}
            </div>
          ) : (
            <div className="overflow-x-auto rounded-md border border-border">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-border bg-muted/50 text-muted-foreground">
                  <tr>
                    <th className="px-3 py-2 font-medium">Filename</th>
                    <th className="px-3 py-2 font-medium">Sample Rate</th>
                    <th className="px-3 py-2 font-medium">Channels</th>
                    <th className="px-3 py-2 font-medium">Duration</th>
                    <th className="px-3 py-2 font-medium">Size</th>
                    <th className="px-3 py-2 font-medium">Uploaded</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border">
                  {filteredAudios.map((a) => (
                    <tr key={a.audio_id} className="hover:bg-muted/20">
                      <td className="px-3 py-2.5">
                        <div className="font-medium">{a.original_filename}</div>
                        <div className="font-mono text-[11px] text-muted-foreground">{a.audio_id}</div>
                      </td>
                      <td className="px-3 py-2.5 font-mono">{a.sample_rate} Hz</td>
                      <td className="px-3 py-2.5 font-mono">{a.channels}</td>
                      <td className="px-3 py-2.5 font-mono">{formatDuration(a.duration_s)}</td>
                      <td className="px-3 py-2.5 font-mono">{formatBytes(a.size_bytes)}</td>
                      <td className="px-3 py-2.5 text-muted-foreground">{formatTimestamp(a.uploaded_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
