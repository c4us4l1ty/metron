"use client";

import * as React from "react";
import Link from "next/link";
import { Activity, ArrowUpRight, Gauge, Table2, Wrench } from "lucide-react";
import { PageOcean } from "@/components/page-ocean";

const CARDS = [
  {
    href: "/overview",
    icon: Gauge,
    title: "System status",
    text: "Check whether the Metron engine is online and what it can do.",
    tint: "text-emerald-300",
    glow: "from-emerald-400/15",
  },
  {
    href: "/analysis",
    icon: Table2,
    title: "Analyze a table",
    text: "Run the measurement pipeline on CSV data with one click.",
    tint: "text-sky-300",
    glow: "from-sky-400/15",
  },
  {
    href: "/tools",
    icon: Wrench,
    title: "Quick tools",
    text: "Compare models, estimate uncertainty and plan experiments.",
    tint: "text-amber-300",
    glow: "from-amber-400/15",
  },
];

export default function DevelopersPage() {
  return (
    <div className="relative -mx-4 -my-5 min-h-[calc(100vh-56px)] px-4 py-8 sm:-mx-6 sm:px-6 lg:-mx-8 lg:min-h-screen lg:px-10 lg:py-12">
      <PageOcean opacity={0.58} />
      <div className="relative z-10 mx-auto w-full max-w-5xl">
        <div className="animate-fade-up">
          <div className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.08] bg-white/[0.035] px-3 py-1 text-[10px] uppercase tracking-[0.14em] text-white/45">
            Developers
          </div>
          <h1 className="mt-4 text-[32px] font-medium tracking-[-0.02em] text-white sm:text-[38px]">
            Under the hood
          </h1>
          <p className="mt-2 max-w-lg text-[13px] leading-relaxed text-white/45">
            Technical pages for checking the engine, running batch data, and testing the methods.
          </p>
        </div>

        <div className="mt-8 grid gap-4 sm:grid-cols-3">
          {CARDS.map((card, index) => {
            const Icon = card.icon;
            return (
              <Link
                key={card.href}
                href={card.href}
                className={`card-lift group relative overflow-hidden rounded-[22px] border border-white/[0.07] bg-[#18181b]/90 p-5 backdrop-blur animate-fade-up stagger-${index + 1}`}
              >
                <div className={`pointer-events-none absolute inset-0 bg-gradient-to-br ${card.glow} to-transparent opacity-70`} />
                <div className="relative flex items-start justify-between gap-3">
                  <div className="flex size-11 items-center justify-center rounded-2xl border border-white/[0.08] bg-black/30">
                    <Icon className={`size-5 ${card.tint}`} />
                  </div>
                  <ArrowUpRight className="size-4 text-white/25 transition-all group-hover:-translate-y-0.5 group-hover:translate-x-0.5 group-hover:text-white/70" />
                </div>
                <h2 className="relative mt-5 text-[15px] font-medium text-white/90">{card.title}</h2>
                <p className="relative mt-1.5 text-[12px] leading-relaxed text-white/42">{card.text}</p>
              </Link>
            );
          })}
        </div>

        <div className="mt-6 flex flex-wrap items-center gap-2 text-[11px] text-white/35 animate-fade-up stagger-4">
          <Activity className="size-3.5 text-emerald-300/70" />
          API docs live in the repository under <code className="rounded bg-white/[0.05] px-1.5 py-0.5 font-mono text-[10px] text-white/55">docs/API.md</code>
        </div>
      </div>
    </div>
  );
}
