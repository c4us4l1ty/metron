"use client";

import * as React from "react";
import Link from "next/link";
import { AudioLines, Film, Loader2, Play, RefreshCw, Trash2, Upload } from "lucide-react";
import { api, apiUrl } from "@/lib/api";
import type { AudioRecord, VideoRecord } from "@/lib/types";
import { PageOcean } from "@/components/page-ocean";
import { cn, formatNumber, formatTime } from "@/lib/utils";

export default function MediaPage() {
  const [tab, setTab] = React.useState<"videos" | "audio">("videos");
  const [videos, setVideos] = React.useState<VideoRecord[]>([]);
  const [audios, setAudios] = React.useState<AudioRecord[]>([]);
  const [loading, setLoading] = React.useState(true);
  const [busy, setBusy] = React.useState<string | null>(null);
  const [error, setError] = React.useState<string | null>(null);
  const videoInputRef = React.useRef<HTMLInputElement>(null);
  const audioInputRef = React.useRef<HTMLInputElement>(null);

  const load = React.useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [videoRes, audioRes] = await Promise.all([
        api<{ videos: VideoRecord[] }>("/v1/videos", { query: { limit: 60 } }).catch(() => ({ videos: [] })),
        api<{ audio: AudioRecord[] }>("/v1/audio", { query: { limit: 60 } }).catch(() => ({ audio: [] })),
      ]);
      setVideos(videoRes.videos ?? []);
      setAudios(audioRes.audio ?? []);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setLoading(false);
    }
  }, []);

  React.useEffect(() => {
    void load();
  }, [load]);

  const uploadVideo = async (file: File) => {
    setBusy("video");
    setError(null);
    try {
      const form = new FormData();
      form.append("file", file);
      await api<VideoRecord>("/v1/videos", { method: "POST", formData: form });
      await load();
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setBusy(null);
    }
  };

  const uploadAudio = async (file: File) => {
    setBusy("audio");
    setError(null);
    try {
      const form = new FormData();
      form.append("file", file);
      await api<AudioRecord>("/v1/audio", { method: "POST", formData: form });
      await load();
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setBusy(null);
    }
  };

  const removeVideo = async (id: string) => {
    try {
      await api(`/v1/videos/${id}`, { method: "DELETE" });
      setVideos((current) => current.filter((item) => item.video_id !== id));
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    }
  };

  const removeAudio = async (id: string) => {
    try {
      await api(`/v1/audio/${id}`, { method: "DELETE" });
      setAudios((current) => current.filter((item) => item.audio_id !== id));
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    }
  };

  return (
    <div className="relative min-h-[calc(100vh-96px)] pb-2">
      <PageOcean opacity={0.46} />
      <div className="relative z-10 mx-auto w-full max-w-6xl">
        <div className="mb-5 flex flex-wrap items-end justify-between gap-3 animate-fade-up">
          <div>
            <h1 className="text-2xl font-semibold tracking-tight text-white">Media library</h1>
            <p className="mt-1 text-xs text-white/45">Your uploaded videos and audio clips in one place.</p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => void load()}
              className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.08] bg-white/[0.03] px-3 py-1.5 text-[11px] text-white/55 transition-colors hover:text-white"
            >
              <RefreshCw className={cn("size-3.5", loading && "animate-spin")} /> Refresh
            </button>
          </div>
        </div>

        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div className="inline-flex rounded-full border border-white/[0.07] bg-white/[0.025] p-1">
            {(["videos", "audio"] as const).map((item) => (
              <button
                key={item}
                type="button"
                onClick={() => setTab(item)}
                className={cn(
                  "inline-flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-[11px] font-medium transition-colors",
                  tab === item ? "bg-white/[0.09] text-white" : "text-white/40 hover:text-white/75",
                )}
              >
                {item === "videos" ? <Film className="size-3.5" /> : <AudioLines className="size-3.5" />}
                {item === "videos" ? `Videos · ${videos.length}` : `Audio · ${audios.length}`}
              </button>
            ))}
          </div>
          <div>
            <input
              ref={videoInputRef}
              type="file"
              accept="video/*"
              className="hidden"
              onChange={(event) => {
                const file = event.target.files?.[0];
                if (file) void uploadVideo(file);
                event.target.value = "";
              }}
            />
            <input
              ref={audioInputRef}
              type="file"
              accept=".wav,audio/wav"
              className="hidden"
              onChange={(event) => {
                const file = event.target.files?.[0];
                if (file) void uploadAudio(file);
                event.target.value = "";
              }}
            />
            {tab === "videos" ? (
              <button
                type="button"
                onClick={() => videoInputRef.current?.click()}
                disabled={Boolean(busy)}
                className="inline-flex items-center gap-1.5 rounded-full bg-white px-3.5 py-1.5 text-[11px] font-medium text-[#0c1424] transition-colors hover:bg-white/90 disabled:opacity-50"
              >
                {busy === "video" ? <Loader2 className="size-3.5 animate-spin" /> : <Upload className="size-3.5" />}
                Upload video
              </button>
            ) : (
              <button
                type="button"
                onClick={() => audioInputRef.current?.click()}
                disabled={Boolean(busy)}
                className="inline-flex items-center gap-1.5 rounded-full bg-white px-3.5 py-1.5 text-[11px] font-medium text-[#0c1424] transition-colors hover:bg-white/90 disabled:opacity-50"
              >
                {busy === "audio" ? <Loader2 className="size-3.5 animate-spin" /> : <Upload className="size-3.5" />}
                Upload WAV
              </button>
            )}
          </div>
        </div>

        {error ? (
          <div className="mb-3 rounded-xl border border-rose-400/25 bg-rose-400/10 px-3 py-2 text-[11px] text-rose-200">{error}</div>
        ) : null}

        {tab === "videos" ? (
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {videos.map((video, index) => (
              <div
                key={video.video_id}
                className={`card-lift overflow-hidden rounded-[20px] border border-white/[0.07] bg-[#18181b]/90 backdrop-blur animate-fade-up stagger-${Math.min(index + 1, 5)}`}
              >
                <div className="relative aspect-video bg-[#0f1012]">
                  <img
                    src={apiUrl(`/v1/videos/${video.video_id}/thumbnail`)}
                    alt=""
                    loading="lazy"
                    className="h-full w-full object-cover opacity-90"
                    onError={(event) => {
                      event.currentTarget.style.display = "none";
                    }}
                  />
                  <span className="absolute bottom-2 right-2 rounded-md bg-black/60 px-1.5 py-0.5 font-mono text-[9px] text-white/70 backdrop-blur">
                    {video.duration_s ? `${Number(video.duration_s).toFixed(1)}s` : formatTime(video.uploaded_at)}
                  </span>
                </div>
                <div className="p-3">
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="truncate text-[12px] font-medium text-white/85">{video.original_filename || video.video_id}</div>
                      <div className="mt-0.5 text-[10px] text-white/35">
                        {video.width ?? "?"}×{video.height ?? "?"} · {formatNumber(video.fps, 2)} fps
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => void removeVideo(video.video_id)}
                      className="rounded-lg p-1.5 text-white/25 transition-colors hover:bg-rose-500/10 hover:text-rose-300"
                      aria-label="Delete video"
                    >
                      <Trash2 className="size-3.5" />
                    </button>
                  </div>
                  <div className="mt-3 flex items-center gap-2">
                    <Link
                      href={`/lab?video_id=${encodeURIComponent(video.video_id)}`}
                      className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-xl bg-white/[0.06] px-3 py-1.5 text-[11px] font-medium text-white/80 transition-colors hover:bg-white/[0.1] hover:text-white"
                    >
                      <Play className="size-3" /> Open in Lab
                    </Link>
                    <a
                      href={apiUrl(`/v1/videos/${video.video_id}/file`)}
                      target="_blank"
                      rel="noreferrer"
                      className="rounded-xl border border-white/[0.08] px-3 py-1.5 text-[11px] text-white/50 transition-colors hover:text-white"
                    >
                      File
                    </a>
                  </div>
                </div>
              </div>
            ))}
            {!loading && videos.length === 0 ? (
              <div className="col-span-full rounded-[22px] border border-dashed border-white/[0.09] bg-[#141416]/60 px-5 py-12 text-center text-xs text-white/40">
                No videos yet. Upload one above, or{" "}
                <Link href="/lab" className="text-white/70 hover:underline">
                  analyze a clip in the Lab
                </Link>
                .
              </div>
            ) : null}
          </div>
        ) : (
          <div className="grid gap-3 sm:grid-cols-2">
            {audios.map((audio) => (
              <div
                key={audio.audio_id}
                className="flex items-center gap-3 rounded-[18px] border border-white/[0.07] bg-[#18181b]/90 p-3 backdrop-blur"
              >
                <div className="flex size-10 shrink-0 items-center justify-center rounded-xl border border-white/[0.08] bg-white/[0.03] text-emerald-300">
                  <AudioLines className="size-4" />
                </div>
                <div className="min-w-0 flex-1">
                  <div className="truncate text-[12px] font-medium text-white/85">{audio.original_filename || audio.audio_id}</div>
                  <div className="mt-0.5 text-[10px] text-white/35">
                    {audio.sample_rate} Hz · {audio.channels} ch · {formatNumber(audio.duration_s, 2)} s
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => void removeAudio(audio.audio_id)}
                  className="rounded-lg p-1.5 text-white/25 transition-colors hover:bg-rose-500/10 hover:text-rose-300"
                  aria-label="Delete audio"
                >
                  <Trash2 className="size-3.5" />
                </button>
              </div>
            ))}
            {!loading && audios.length === 0 ? (
              <div className="col-span-full rounded-[22px] border border-dashed border-white/[0.09] bg-[#141416]/60 px-5 py-10 text-center text-xs text-white/40">
                No audio clips yet. Upload an uncompressed WAV file to see its envelope.
              </div>
            ) : null}
          </div>
        )}
      </div>
    </div>
  );
}
