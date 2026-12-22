"use client";

import * as React from "react";
import { SharkOcean } from "@/components/shark-ocean";

/** Subtle animated ASCII ocean for calm pages (history, hubs, simple tools). */
export function PageOcean({ opacity = 0.48 }: { opacity?: number }) {
  return (
    <div className="pointer-events-none fixed inset-0 z-0 overflow-hidden" aria-hidden>
      <div className="absolute inset-0" style={{ opacity }}>
        <SharkOcean className="h-full w-full" />
      </div>
      <div className="absolute inset-0 bg-[radial-gradient(ellipse_76%_62%_at_50%_25%,rgba(11,11,13,0.62)_0%,rgba(11,11,13,0.38)_55%,rgba(11,11,13,0.84)_100%)]" />
    </div>
  );
}
