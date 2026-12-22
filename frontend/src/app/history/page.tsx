"use client";

import * as React from "react";
import Link from "next/link";
import {
  Activity,
  ArrowUpRight,
  Clock,
  Film,
  Loader2,
  Microscope,
  Palette,
  Sprout,
  Sun,
  Trash2,
} from "lucide-react";
import { api, apiUrl } from "@/lib/api";
import type { LabMode, SavedAnalysisSummary } from "@/lib/types";
import { cn } from "@/lib/utils";
import { PageOcean } from "@/components/page-ocean";

const MODE_META: Record<
  LabMode,
  { label: string; icon: React.ComponentType<{ className?: string }>; tint: string; pill: string; glow: string }
> = {
  motion: { label: "Motion", icon: Activity, tint: "text-sky-300", pill: "bg-sky-400/15 text-sky-200", glow: "from-sky-500/20" },
  growth: { label: "Growth", icon: Sprout, tint: "text-emerald-300", pill: "bg-emerald-400/15 text-emerald-200", glow: "from-emerald-500/20" },
  color: { label: "Colour", icon: Palette, tint: "text-violet-300", pill: "bg-violet-400/15 text-violet-200", glow: "from-violet-500/20" },
  particles: { label: "Particles", icon: Microscope, tint: "text-amber-300", pill: "bg-amber-400/15 text-amber-200", glow: "from-amber-500/20" },
  photometry: { label: "Light", icon: Sun, tint: "text-rose-300", pill: "bg-rose-400/15 text-rose-200", glow: "from-rose-500/20" },
};

function formatMetric(value: number): string {
  const magnitude = Math.abs(value);
  if (magnitude >= 1000) return value.toLocaleString(undefined, { maximumFractionDigits: 0 });
  if (magnitude >= 100) return value.toFixed(1);
  if (magnitude >= 10) return value.toFixed(2);
  return value.toFixed(3).replace(/\.?0+$/, "");
}

function friendlyType(item: SavedAnalysisSummary): string {
  const raw = (item.content_type || "").replace(/_/g, " ").trim();
  if (raw) return raw.charAt(0).toUpperCase() + raw.slice(1);
  return `${MODE_META[item.mode]?.label ?? "Video"} analysis`;
}

function cleanTitle(filename: string): string {
  const stripped = filename.replace(/\.[a-z0-9]{2,5}$/i, "");
  return stripped.length > 52 ? `${stripped.slice(0, 49)}…` : stripped;
}

function savedLabel(timestamp: number): string {
  const date = new Date(timestamp * 1000);
  const delta = Date.now() / 1000 - timestamp;
  if (delta < 60) return "Just now";
  if (delta < 3600) return `${Math.floor(delta / 60)} min ago`;
  if (delta < 86400) return `${Math.floor(delta / 3600)} h ago`;
  return date.toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

export default function HistoryPage() {
  const [items, setItems] = React.useState<SavedAnalysisSummary[]>([]);
  const [loading, setLoading] = React.useState(true);
  const [error, setError] = React.useState<string | null>(null);
  const [deleting, setDeleting] = React.useState<string | null>(null);

  const load = React.useCallback(async () => {
    try {
      const response = await api<{ analyses: SavedAnalysisSummary[] }>("/v1/lab/analyses", { query: { limit: 60 } });
      setItems(response.analyses ?? []);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setLoading(false);
    }
  }, []);

  React.useEffect(() => {
    void load();
  }, [load]);

  const remove = async (id: string) => {
    if (deleting) return;
    setDeleting(id);
    try {
      await api(`/v1/lab/analyses/${encodeURIComponent(id)}`, { method: "DELETE" });
      setItems((current) => current.filter((item) => item.analysis_id !== id));
      window.dispatchEvent(new Event("metron:analyses-updated"));
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setDeleting(null);
    }
  };

  return (
    <div className="relative -mx-4 -my-5 min-h-[calc(100vh-56px)] px-4 py-7 sm:-mx-6 sm:px-6 lg:-mx-8 lg:min-h-screen lg:px-10 lg:py-10">
      <PageOcean opacity={0.58} />
      <div className="relative z-10 mx-auto w-full max-w-6xl">
        <div className="flex flex-wrap items-end justify-between gap-4 animate-fade-up">
          <div>
            <h1 className="text-[32px] font-medium tracking-[-0.02em] text-white sm:text-[38px]">History</h1>
            <p className="mt-1.5 text-[13px] text-white/45">
              Your saved analyses. Open any card to see its graphs and measurements instantly.
            </p>
          </div>
        </div>

        {error ? (
          <div className="mt-5 rounded-xl border border-rose-400/25 bg-rose-400/10 px-4 py-2.5 text-xs text-rose-200">
            {error}
          </div>
        ) : null}

        {!loading && error && items.length === 0 ? (
          <div className="mt-10 flex flex-col items-center justify-center rounded-[24px] border border-rose-400/20 bg-rose-400/[0.06] px-6 py-14 text-center">
            <h2 className="text-lg font-medium text-white">Could not load history</h2>
            <p className="mt-1 max-w-md text-xs leading-relaxed text-rose-200/80">{error}</p>
            <button
              type="button"
              onClick={() => {
                setError(null);
                setLoading(true);
                void load();
              }}
              className="mt-5 inline-flex items-center gap-1.5 rounded-full bg-white px-4 py-2 text-xs font-medium text-[#111214] transition-transform hover:scale-[1.02]"
            >
              Try again
            </button>
          </div>
        ) : loading ? (
          <div className="mt-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {Array.from({ length: 6 }).map((_, index) => (
              <div key={index} className="rounded-[22px] border border-white/[0.06] bg-[#18181b]/80 p-3">
                <div className="aspect-video w-full rounded-[15px] shimmer" />
                <div className="mt-4 space-y-2 px-1.5 pb-1">
                  <div className="h-3.5 w-2/3 rounded shimmer" />
                  <div className="h-2.5 w-full rounded shimmer" />
                  <div className="h-6 w-1/2 rounded-lg shimmer" />
                </div>
              </div>
            ))}
          </div>
        ) : items.length === 0 ? (
          <div className="mt-10 flex flex-col items-center justify-center rounded-[24px] border border-dashed border-white/[0.1] bg-[#141416]/70 px-6 py-16 text-center backdrop-blur animate-fade-up">
            <div className="flex size-14 items-center justify-center rounded-2xl border border-white/[0.08] bg-white/[0.04] text-white/70">
              <Film className="size-6" />
            </div>
            <h2 className="mt-4 text-lg font-medium text-white">Nothing saved yet</h2>
            <p className="mt-1 max-w-sm text-xs leading-relaxed text-white/40">
              Analyze a bouncing ball, a plant timelapse, or any short clip. Results are saved here automatically.
            </p>
            <Link
              href="/lab"
              className="mt-5 inline-flex items-center gap-1.5 rounded-full bg-white px-4 py-2 text-xs font-medium text-[#111214] transition-transform hover:scale-[1.02]"
            >
              Analyze a video <ArrowUpRight className="size-3.5" />
            </Link>
          </div>
        ) : (
          <div className="mt-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {items.map((item, index) => {
              const meta = MODE_META[item.mode] ?? MODE_META.motion;
              const Icon = meta.icon;
              const title = cleanTitle(item.filename || `${meta.label} analysis`);
              const kindLabel = friendlyType(item);
              return (
                <div
                  key={item.analysis_id}
                  className={cn(
                    "card-lift group relative rounded-[22px] border border-white/[0.07] bg-[#18181b]/90 p-3 shadow-[0_24px_60px_-40px_rgba(0,0,0,0.9)] backdrop-blur transition-colors hover:border-white/[0.15] hover:bg-[#1c1c20] animate-fade-up",
                    `stagger-${Math.min(index + 1, 5)}`,
                  )}
                >
                  <Link
                    href={`/lab?analysis_id=${encodeURIComponent(item.analysis_id)}`}
                    className="block focus:outline-none"
                  >
                    <div className="relative aspect-video overflow-hidden rounded-[15px] border border-white/[0.06] bg-[#0f1012]">
                      {item.has_thumbnail && item.video_id ? (
                        <img
                          src={apiUrl(`/v1/lab/analyses/${encodeURIComponent(item.analysis_id)}/thumbnail`)}
                          alt=""
                          loading="lazy"
                          className="h-full w-full object-cover opacity-90 transition-transform duration-500 group-hover:scale-[1.04] group-hover:opacity-100"
                          onError={(event) => {
                            event.currentTarget.style.display = "none";
                          }}
                        />
                      ) : (
                        <div className={cn("flex h-full w-full items-center justify-center bg-gradient-to-br to-transparent", meta.glow)}>
                          <Icon className={cn("size-10", meta.tint)} />
                        </div>
                      )}
                      <div className="pointer-events-none absolute inset-0 bg-gradient-to-t from-black/55 via-transparent to-black/10" />
                      <span
                        className={cn(
                          "absolute left-2.5 top-2.5 inline-flex items-center gap-1 rounded-lg px-2 py-1 text-[10px] font-medium backdrop-blur-md",
                          meta.pill,
                        )}
                      >
                        <Icon className="size-3" /> {meta.label}
                      </span>
                      {item.duration_s ? (
                        <span className="absolute bottom-2.5 right-2.5 rounded-md bg-black/55 px-1.5 py-0.5 font-mono text-[9px] text-white/70 backdrop-blur">
                          {Number(item.duration_s).toFixed(1)}s
                        </span>
                      ) : null}
                    </div>

                    <div className="px-1.5 pb-1 pt-3.5">
                      <div className="flex items-start gap-2">
                        <span className="mt-0.5 flex size-6 shrink-0 items-center justify-center rounded-lg border border-white/[0.07] bg-white/[0.03]">
                          <Icon className={cn("size-3.5", meta.tint)} />
                        </span>
                        <h2 className="line-clamp-2 text-[14px] font-medium leading-snug text-white/90">{title}</h2>
                      </div>
                      <p className="mt-1.5 truncate px-0.5 text-[11px] text-white/35">
                        {kindLabel}
                        {item.graph_count > 0 ? ` · ${item.graph_count} graphs` : ""}
                      </p>
                      <div className="mt-3 flex flex-wrap items-center gap-1.5">
                        {item.measurements.slice(0, 2).map((measurement) => (
                          <span
                            key={measurement.id ?? measurement.label}
                            className="inline-flex max-w-full items-baseline gap-1 rounded-lg bg-emerald-500/[0.13] px-2.5 py-1 text-[11px] text-emerald-300"
                          >
                            <span className="truncate max-w-[92px] text-emerald-200/70">{measurement.label}</span>
                            <span className="font-mono font-medium">{formatMetric(measurement.value)}</span>
                            <span className="text-[9px] text-emerald-200/55">{measurement.unit}</span>
                          </span>
                        ))}
                        {item.measurements.length === 0 ? (
                          <span className="rounded-lg bg-white/[0.05] px-2.5 py-1 text-[11px] text-white/45">Saved result</span>
                        ) : null}
                      </div>
                      <div className="mt-3.5 flex items-center justify-between text-[10px] text-white/30">
                        <span className="inline-flex items-center gap-1">
                          <Clock className="size-3" /> {savedLabel(item.saved_at)}
                        </span>
                        <span className="inline-flex items-center gap-1 text-white/35 transition-colors group-hover:text-white/70">
                          Open <ArrowUpRight className="size-3" />
                        </span>
                      </div>
                    </div>
                  </Link>
                  <button
                    type="button"
                    onClick={() => void remove(item.analysis_id)}
                    className="absolute right-4 top-4 z-10 rounded-lg border border-white/10 bg-black/45 p-1.5 text-white/45 opacity-70 backdrop-blur transition-all hover:border-rose-400/30 hover:bg-rose-500/20 hover:text-rose-200 focus:opacity-100 group-hover:opacity-100 md:opacity-0"
                    aria-label="Delete analysis"
                    title="Delete"
                  >
                    {deleting === item.analysis_id ? (
                      <Loader2 className="size-3.5 animate-spin" />
                    ) : (
                      <Trash2 className="size-3.5" />
                    )}
                  </button>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
