"use client";

import * as React from "react";

export function SharkOcean({ className }: { className?: string }) {
  const canvasRef = React.useRef<HTMLCanvasElement>(null);

  React.useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    let disposed = false;
    let engine: { destroy: () => void } | null = null;
    void import("@/lib/ascii-sharks").then(({ OceanEngine }) => {
      if (disposed) return;
      engine = new OceanEngine(
        canvas,
        [
          { kind: "classic", size: 0.72 },
          { kind: "classic", size: 0.48 },
          { kind: "classic", size: 0.6 },
          { kind: "classic", size: 0.42 },
        ],
        {
          fish: 10,
          theme: "dark",
          stage: "full",
          pointer: false,
          clearCentre: true,
          contain: true,
          alwaysAnimate: true,
          speed: 1.8,
        },
      );
    });
    return () => {
      disposed = true;
      engine?.destroy();
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden
      className={className}
      style={{ fontFamily: '"JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace', width: "100%", height: "100%" }}
    />
  );
}
