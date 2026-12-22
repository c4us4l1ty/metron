import * as React from "react";
import { AlertTriangle, CheckCircle2, Loader2 } from "lucide-react";
import { cn } from "@/lib/utils";

export function ErrorNotice({ message, className }: { message: string | null; className?: string }) {
  if (!message) return null;
  return (
    <div
      className={cn(
        "flex items-start gap-2 rounded-lg border border-destructive/35 bg-destructive/5 px-3 py-2 text-xs text-destructive",
        className,
      )}
    >
      <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
      <span className="break-words font-mono">{message}</span>
    </div>
  );
}

/** Confirmation banner — kept separate from ErrorNotice so a successful action
 *  is never rendered as a failure. */
export function SuccessNotice({ message, className }: { message: string | null; className?: string }) {
  if (!message) return null;
  return (
    <div
      className={cn(
        "flex items-start gap-2 rounded-lg border border-emerald-500/35 bg-emerald-500/5 px-3 py-2 text-xs text-emerald-300",
        className,
      )}
    >
      <CheckCircle2 className="mt-0.5 size-3.5 shrink-0" />
      <span className="break-words font-mono">{message}</span>
    </div>
  );
}



export function LoadingInline({ label = "Working…" }: { label?: string }) {
  return (
    <span className="inline-flex items-center gap-1.5 text-xs text-muted-foreground">
      <Loader2 className="size-3.5 animate-spin" /> {label}
    </span>
  );
}

export function StatusPill({ status }: { status: string | null | undefined }) {
  const value = String(status ?? "unknown");
  const tone =
    ["succeeded", "ok", "alive", "confirmed", "quantified", "estimated", "calibrated_estimate"].includes(value)
      ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
      : ["failed", "error", "rejected", "invalid"].includes(value)
        ? "border-rose-500/30 bg-rose-500/10 text-rose-300"
        : ["queued", "running", "provisional", "indeterminate"].includes(value)
          ? "border-amber-500/30 bg-amber-500/10 text-amber-300"
          : "border-border bg-muted text-muted-foreground";
  return (
    <span className={cn("inline-flex items-center rounded-full border px-2 py-0.5 font-mono text-[10px]", tone)}>
      {value}
    </span>
  );
}
