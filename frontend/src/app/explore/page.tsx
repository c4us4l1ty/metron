"use client";

import * as React from "react";
import Link from "next/link";
import { ArrowUpRight, Boxes, Film, FlaskConical, Layers } from "lucide-react";
import { PageOcean } from "@/components/page-ocean";

const CARDS = [
  {
    href: "/domains",
    icon: FlaskConical,
    title: "Science examples",
    text: "One-click spectra, growth, decay and motion examples across seven sciences.",
    tint: "text-amber-300",
    glow: "from-amber-400/15",
  },
  {
    href: "/media",
    icon: Film,
    title: "Media library",
    text: "Every video and audio clip you have uploaded, ready to preview or analyze.",
    tint: "text-sky-300",
    glow: "from-sky-400/15",
  },
  {
    href: "/worlds",
    icon: Boxes,
    title: "3D worlds",
    text: "Saved 3D scenes reconstructed from your videos.",
    tint: "text-violet-300",
    glow: "from-violet-400/15",
  },
  {
    href: "/knowledge",
    icon: Layers,
    title: "Evidence & claims",
    text: "See what each result can honestly support — and what it cannot.",
    tint: "text-emerald-300",
    glow: "from-emerald-400/15",
  },
];

export default function ExplorePage() {
  return (
    <div className="relative -mx-4 -my-5 min-h-[calc(100vh-56px)] px-4 py-8 sm:-mx-6 sm:px-6 lg:-mx-8 lg:min-h-screen lg:px-10 lg:py-12">
      <PageOcean opacity={0.58} />
      <div className="relative z-10 mx-auto w-full max-w-5xl">
        <div className="animate-fade-up">
          <div className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.08] bg-white/[0.035] px-3 py-1 text-[10px] uppercase tracking-[0.14em] text-white/45">
            Explore
          </div>
          <h1 className="mt-4 text-[32px] font-medium tracking-[-0.02em] text-white sm:text-[38px]">
            More to look at
          </h1>
          <p className="mt-2 max-w-lg text-[13px] leading-relaxed text-white/45">
            Pick a page. Each one does one simple thing — no setup required.
          </p>
        </div>

        <div className="mt-8 grid gap-4 sm:grid-cols-2">
          {CARDS.map((card, index) => {
            const Icon = card.icon;
            return (
              <Link
                key={card.href}
                href={card.href}
                className={`card-lift group relative overflow-hidden rounded-[22px] border border-white/[0.07] bg-[#18181b]/90 p-5 backdrop-blur animate-fade-up stagger-${index + 1}`}
              >
                <div className={`pointer-events-none absolute inset-0 bg-gradient-to-br ${card.glow} to-transparent opacity-70`} />
                <div className="relative flex items-start justify-between gap-4">
                  <div className="flex size-11 items-center justify-center rounded-2xl border border-white/[0.08] bg-black/30">
                    <Icon className={`size-5 ${card.tint}`} />
                  </div>
                  <ArrowUpRight className="size-4 text-white/25 transition-all group-hover:-translate-y-0.5 group-hover:translate-x-0.5 group-hover:text-white/70" />
                </div>
                <h2 className="relative mt-5 text-[16px] font-medium text-white/90">{card.title}</h2>
                <p className="relative mt-1.5 text-[12px] leading-relaxed text-white/42">{card.text}</p>
              </Link>
            );
          })}
        </div>
      </div>
    </div>
  );
}
