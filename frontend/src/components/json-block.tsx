"use client";

import * as React from "react";
import { AlertTriangle, Check, Copy, Download } from "lucide-react";
import { Button } from "@/components/ui/button";
import { prettyJson } from "@/lib/utils";

/**
 * Hard cap on how much JSON is painted into the DOM.
 *
 * A result envelope with tens of thousands of observations serialises to
 * megabytes of text; feeding that to a single <pre> can lock the tab for
 * seconds. The full payload stays available through Copy and Download.
 */
const MAX_RENDER_CHARS = 400_000;

/** Copy with a fallback for non-secure contexts where `navigator.clipboard`
 *  is undefined (e.g. the console served over plain http on a LAN address). */
async function copyToClipboard(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // fall through to the legacy path
  }
  try {
    const area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.style.position = "fixed";
    area.style.top = "0";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    const ok = document.execCommand("copy");
    area.remove();
    return ok;
  } catch {
    return false;
  }
}

export function JsonBlock({
  value,
  maxHeight = "28rem",
  filename = "metron-response.json",
  actions = true,
}: {
  value: unknown;
  maxHeight?: string;
  filename?: string;
  actions?: boolean;
}) {
  const [copyState, setCopyState] = React.useState<"idle" | "copied" | "failed">("idle");
  const text = typeof value === "string" ? value : prettyJson(value);
  const truncated = text.length > MAX_RENDER_CHARS;
  const shown = truncated ? text.slice(0, MAX_RENDER_CHARS) : text;

  const copy = async () => {
    const ok = await copyToClipboard(text);
    setCopyState(ok ? "copied" : "failed");
    window.setTimeout(() => setCopyState("idle"), 2000);
  };

  const download = () => {
    const blob = new Blob([text], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = filename;
    anchor.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="relative overflow-hidden rounded-lg border bg-background/70">
      {actions ? (
        <div className="absolute top-2 right-2 z-10 flex gap-1">
          <Button variant="outline" size="icon" className="size-7" onClick={copy} aria-label="Copy JSON">
            {copyState === "copied" ? (
              <Check className="size-3.5 text-emerald-400" />
            ) : copyState === "failed" ? (
              <AlertTriangle className="size-3.5 text-amber-400" />
            ) : (
              <Copy className="size-3.5" />
            )}
          </Button>
          <Button variant="outline" size="icon" className="size-7" onClick={download} aria-label="Download JSON">
            <Download className="size-3.5" />
          </Button>
        </div>
      ) : null}
      {copyState === "failed" ? (
        <div className="border-b border-amber-500/30 bg-amber-500/5 px-4 py-1.5 pr-24 text-[11px] text-amber-300">
          Copy was blocked by the browser — use Download instead.
        </div>
      ) : null}
      {truncated ? (
        <div className="border-b border-sky-500/30 bg-sky-500/5 px-4 py-1.5 pr-24 text-[11px] text-sky-200">
          Showing the first {Math.round(MAX_RENDER_CHARS / 1000)} KB of{" "}
          {Math.round(text.length / 1000)} KB to keep the page responsive. Copy and Download still give the full payload.
        </div>
      ) : null}
      <pre
        className="scrollbar-thin overflow-auto p-4 font-mono text-xs leading-relaxed text-muted-foreground"
        style={{ maxHeight, paddingRight: actions ? "5rem" : undefined }}
      >
        {shown}
      </pre>
    </div>
  );
}
