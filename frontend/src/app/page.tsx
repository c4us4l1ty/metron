"use client";

import * as React from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import {
  ArrowUpRight,
  Cpu,
  Film,
  FlaskConical,
  HardDriveDownload,
  Loader2,
  Upload,
} from "lucide-react";
import { api } from "@/lib/api";
import type { VideoRecord } from "@/lib/types";
import { cn } from "@/lib/utils";
import { SharkOcean } from "@/components/shark-ocean";
import { ScienceStack } from "@/components/science-stack";

const TRUST = [
  { icon: Cpu, label: "Computed on CPU, not guessed" },
  { icon: HardDriveDownload, label: "Saved to History automatically" },
  { icon: FlaskConical, label: "Uncertainty shown on every number" },
];

export default function HomePage() {
  const router = useRouter();
  const fileInputRef = React.useRef<HTMLInputElement>(null);
  const [dragActive, setDragActive] = React.useState(false);
  const [busy, setBusy] = React.useState<string | null>(null);
  const [error, setError] = React.useState<string | null>(null);

  const openFile = async (file: File) => {
    // Datasets (spectrum, growth curve, light curve, sensor log…) route to the
    // data console; videos go to the video lab.
    if (/\.(csv|tsv|txt)$/i.test(file.name) || file.type === "text/csv") {
      setError(null);
      setBusy(`Reading ${file.name}…`);
      try {
        const text = await file.text();
        window.sessionStorage.setItem("metron:csv-import", JSON.stringify({ name: file.name, text }));
        router.push("/domains");
      } catch (caught) {
        setBusy(null);
        setError(caught instanceof Error ? caught.message : String(caught));
      }
      return;
    }
    if (!/\.(mp4|m4v|mov|avi|mkv|webm|mpg|mpeg)$/i.test(file.name) && !file.type.startsWith("video/")) {
      setError("Choose a video (MP4, MOV, WebM, AVI…) or a dataset file (CSV).");
      return;
    }
    setError(null);
    setBusy(`Uploading ${file.name}…`);
    try {
      const form = new FormData();
      form.append("file", file);
      const uploaded = await api<VideoRecord>("/v1/videos", { method: "POST", formData: form });
      router.push(`/lab?video_id=${encodeURIComponent(uploaded.video_id)}`);
    } catch (caught) {
      setBusy(null);
      setError(caught instanceof Error ? caught.message : String(caught));
    }
  };

  return (
    <>
      <div className="pointer-events-none fixed inset-0 z-0 overflow-hidden">
        <div className="absolute inset-0 opacity-[0.85]">
          <SharkOcean className="h-full w-full" />
        </div>
        <div className="absolute inset-0 bg-[radial-gradient(ellipse_74%_60%_at_50%_34%,rgba(11,11,13,0.66)_0%,rgba(11,11,13,0.3)_55%,rgba(11,11,13,0.8)_100%)]" />
        <div className="absolute inset-x-0 bottom-0 h-48 bg-gradient-to-t from-[#0b0b0d] via-[#0b0b0d]/65 to-transparent" />
      </div>

      <div className="relative z-10 mx-auto flex min-h-[calc(100vh-3rem)] w-full max-w-3xl flex-col justify-center pb-12 pt-10">
        <div className="pointer-events-none absolute inset-x-0 top-0 h-[420px] hero-dots opacity-60" />

        <section className="relative flex flex-col items-center text-center">
          <div className="animate-fade-up inline-flex items-center gap-2 rounded-full border border-white/[0.09] bg-white/[0.03] px-3 py-1 text-[11px] text-white/55 backdrop-blur">
            <span className="relative flex size-1.5">
              <span className="absolute inline-flex size-full rounded-full bg-white/60 animate-breathe" />
              <span className="relative inline-flex size-1.5 rounded-full bg-white/80" />
            </span>
            Observation → evidence → scientific claims
          </div>

          <h1 className="animate-fade-up stagger-1 mt-6 bg-gradient-to-b from-white via-white to-white/50 bg-clip-text text-[56px] font-semibold leading-none tracking-[-0.055em] text-transparent sm:text-[76px]">
            Metron
          </h1>
          <p className="animate-fade-up stagger-2 mt-4 max-w-lg text-[13.5px] leading-relaxed text-white/45">
            Drop a short clip — or a dataset. Get measured physics, real graphs, and an honest line
            between what the data proves and what it only suggests.
          </p>

          {/* Dropzone — deliberately not an input field */}
          <div
            onDragOver={(event) => {
              event.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={(event) => {
              event.preventDefault();
              setDragActive(false);
              const file = event.dataTransfer.files?.[0];
              if (file) void openFile(file);
            }}
            className={cn(
              "animate-fade-up stagger-3 relative mt-9 w-full overflow-hidden rounded-[22px] border text-left transition-all duration-300",
              dragActive
                ? "border-white/35 bg-white/[0.055] shadow-[0_30px_90px_-40px_rgba(255,255,255,0.25)]"
                : "border-white/[0.09] bg-[#131316]/80 shadow-[0_26px_80px_-42px_rgba(0,0,0,0.95)] hover:border-white/[0.16] hover:bg-[#161619]/85",
            )}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="video/*,.avi,.mkv,.mov,.m4v,.webm,.csv,.tsv,.txt"
              className="hidden"
              onChange={(event) => {
                const file = event.target.files?.[0];
                if (file) void openFile(file);
                event.target.value = "";
              }}
            />

            <div className="flex flex-col gap-4 p-4 sm:flex-row sm:items-center sm:gap-5 sm:p-5">
              <div
                className={cn(
                  "flex size-12 shrink-0 items-center justify-center rounded-2xl border transition-all duration-300 group-hover:-translate-y-0.5",
                  dragActive
                    ? "border-white/25 bg-white/10 text-white"
                    : "border-white/[0.09] bg-white/[0.035] text-white/70",
                )}
              >
                {busy ? <Loader2 className="size-5 animate-spin" /> : <Upload className="size-5" />}
              </div>

              <div className="min-w-0 flex-1">
                <div className="text-[14.5px] font-medium tracking-[-0.01em] text-white/90">
                  {busy ?? (dragActive ? "Release to analyze" : "Drop a video or dataset to analyze")}
                </div>
                <div className="mt-1 text-[11.5px] leading-relaxed text-white/38">
                  MP4 · MOV · WebM · AVI · 3–10 s clip — or a CSV: spectrum, growth curve, light curve, sensor log
                </div>
              </div>

              <div className="flex shrink-0 items-center gap-2">
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  disabled={Boolean(busy)}
                  className="inline-flex items-center gap-1.5 rounded-full bg-white px-4 py-2 text-[12px] font-semibold text-[#0b0b0d] transition-all duration-200 hover:bg-white/90 active:scale-[0.98] disabled:opacity-40"
                >
                  <Film className="size-3.5" />
                  Choose file
                </button>
                <Link
                  href="/lab"
                  className="inline-flex items-center gap-1 rounded-full border border-white/[0.1] px-3.5 py-2 text-[12px] text-white/60 transition-colors hover:border-white/25 hover:text-white"
                >
                  Open lab
                  <ArrowUpRight className="size-3.5" />
                </Link>
              </div>
            </div>

            <div
              className={cn(
                "h-px w-full origin-left bg-gradient-to-r from-transparent via-white/25 to-transparent transition-opacity duration-500",
                busy ? "opacity-100" : "opacity-0",
              )}
            />
          </div>

          {error ? (
            <div className="mt-3 w-full rounded-xl border border-rose-400/25 bg-rose-400/10 px-4 py-2 text-left text-xs text-rose-200">
              {error}
            </div>
          ) : null}

          <div className="animate-fade-up stagger-4 mt-4 flex flex-wrap items-center justify-center gap-x-5 gap-y-2">
            {TRUST.map((item) => {
              const Icon = item.icon;
              return (
                <span key={item.label} className="inline-flex items-center gap-1.5 text-[11px] text-white/32">
                  <Icon className="size-3 text-white/28" />
                  {item.label}
                </span>
              );
            })}
          </div>

          <ScienceStack className="animate-fade-up mt-12 w-full" />
        </section>
      </div>
    </>
  );
}
