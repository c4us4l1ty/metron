"use client";

import React, { Suspense, useEffect, useState } from "react";
import { useSearchParams } from "next/navigation";
import { LineChart, RefreshCw, Search, Code2, AlertCircle, Layers } from "lucide-react";
import { api } from "@/lib/api";
import type { EventHypothesis, JobRecord, Measurement, WorldEnvelope, WorldSummary } from "@/lib/types";
import { formatTimestamp } from "@/lib/utils";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";

function formatValue(val: number[] | null | undefined): string {
  if (!val || val.length === 0) return "—";
  if (val.length === 1) return Number.isFinite(val[0]) ? val[0].toPrecision(4) : "—";
  return `[${val.map((v) => (Number.isFinite(v) ? v.toPrecision(3) : "—")).join(", ")}]`;
}

function AnalysisContent() {
  const searchParams = useSearchParams();
  const initialId = searchParams.get("id") || "";

  const [worlds, setWorlds] = useState<WorldSummary[]>([]);
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [selectedId, setSelectedId] = useState(initialId);
  const [lookupInput, setLookupInput] = useState(initialId);
  const [world, setWorld] = useState<WorldEnvelope | null>(null);
  const [showRawJson, setShowRawJson] = useState(false);

  const [loadingList, setLoadingList] = useState(true);
  const [loadingWorld, setLoadingWorld] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadIndex = async () => {
    setLoadingList(true);
    setError(null);
    try {
      const [wRes, jRes] = await Promise.all([
        api<{ worlds?: WorldSummary[] } | WorldSummary[]>("/worlds").catch(() => []),
        api<{ jobs?: JobRecord[] } | JobRecord[]>("/jobs").catch(() => []),
      ]);
      const worldList = Array.isArray(wRes) ? wRes : wRes.worlds || [];
      const jobList = Array.isArray(jRes) ? jRes : jRes.jobs || [];
      setWorlds(worldList);
      setJobs(jobList);
      if (!selectedId && worldList.length > 0) {
        setSelectedId(worldList[0].analysis_id);
        setLookupInput(worldList[0].analysis_id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load analyses");
    } finally {
      setLoadingList(false);
    }
  };

  const loadWorld = async (analysisId: string) => {
    if (!analysisId.trim()) return;
    setLoadingWorld(true);
    setError(null);
    try {
      const data = await api<WorldEnvelope>(`/worlds/${encodeURIComponent(analysisId.trim())}`);
      setWorld(data);
    } catch (err) {
      setWorld(null);
      setError(err instanceof Error ? err.message : `Could not load analysis ${analysisId}`);
    } finally {
      setLoadingWorld(false);
    }
  };

  useEffect(() => {
    void loadIndex();
  }, []);

  useEffect(() => {
    if (selectedId) {
      void loadWorld(selectedId);
    }
  }, [selectedId]);

  const handleLookup = (e: React.FormEvent) => {
    e.preventDefault();
    if (lookupInput.trim()) {
      setSelectedId(lookupInput.trim());
    }
  };

  const measurements: Measurement[] = world?.world_model?.measurements || [];
  const events: EventHypothesis[] = world?.world_model?.event_hypotheses || [];
  const observations = world?.world_model?.observations || [];
  const entities = world?.world_model?.entities || [];

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between border-b border-border pb-4">
        <div>
          <div className="flex items-center gap-2">
            <Badge variant="signal">Analysis Explorer</Badge>
            <span className="text-xs text-muted-foreground font-mono">GET /worlds · GET /jobs</span>
          </div>
          <h1 className="mt-1.5 text-2xl font-semibold tracking-tight">Measurements &amp; World State</h1>
          <p className="text-sm text-muted-foreground">
            Inspect computed physical quantities, uncertainty bounds, event hypotheses, and observation provenance.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <Button variant="outline" size="sm" onClick={() => setShowRawJson((prev) => !prev)} disabled={!world}>
            <Code2 className="h-3.5 w-3.5" />
            {showRawJson ? "Hide JSON" : "Raw JSON"}
          </Button>
          <Button variant="outline" size="sm" onClick={() => void loadIndex()} disabled={loadingList}>
            <RefreshCw className={`h-3.5 w-3.5 ${loadingList ? "animate-spin" : ""}`} />
            Refresh
          </Button>
        </div>
      </div>

      <form onSubmit={handleLookup} className="flex flex-col sm:flex-row gap-2 max-w-xl">
        <div className="relative flex-1">
          <Search className="absolute left-3 top-2.5 h-4 w-4 text-muted-foreground" />
          <Input
            value={lookupInput}
            onChange={(e) => setLookupInput(e.target.value)}
            placeholder="Enter analysis_id…"
            className="pl-9 font-mono text-xs"
          />
        </div>
        <Button type="submit" variant="signal" size="sm" disabled={loadingWorld}>
          Load Analysis
        </Button>
      </form>

      {error && (
        <div className="flex items-start gap-2 rounded-md border border-warning/40 bg-warning/10 p-3 text-xs text-warning">
          <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
          <span>{error}</span>
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-12">
        <div className="space-y-4 lg:col-span-4">
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2 text-base">
                <Layers className="h-4 w-4 text-signal" />
                Saved Analyses ({worlds.length})
              </CardTitle>
              <CardDescription>Select a world-model revision to inspect.</CardDescription>
            </CardHeader>
            <CardContent className="space-y-2">
              {worlds.length === 0 ? (
                <div className="text-xs text-muted-foreground">No saved analyses found yet.</div>
              ) : (
                worlds.map((w) => (
                  <button
                    key={w.analysis_id}
                    type="button"
                    onClick={() => {
                      setSelectedId(w.analysis_id);
                      setLookupInput(w.analysis_id);
                    }}
                    className={`w-full rounded-md border p-3 text-left text-xs transition-colors cursor-pointer ${
                      selectedId === w.analysis_id
                        ? "border-signal bg-signal-muted/40"
                        : "border-border hover:bg-accent/50"
                    }`}
                  >
                    <div className="font-mono font-medium truncate">{w.analysis_id}</div>
                    <div className="mt-1 flex items-center justify-between text-[11px] text-muted-foreground">
                      <span>rev {w.current_revision}</span>
                      <span>{formatTimestamp(w.updated_at)}</span>
                    </div>
                  </button>
                ))
              )}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="text-base">Recent Jobs ({jobs.length})</CardTitle>
            </CardHeader>
            <CardContent className="space-y-2">
              {jobs.length === 0 ? (
                <div className="text-xs text-muted-foreground">No jobs recorded.</div>
              ) : (
                jobs.slice(0, 8).map((j) => (
                  <div key={j.id} className="flex items-center justify-between rounded-md border border-border p-2.5 text-xs">
                    <div className="min-w-0 pr-2">
                      <div className="font-mono truncate">{j.id}</div>
                      <div className="text-[11px] text-muted-foreground">{j.kind}</div>
                    </div>
                    <Badge
                      variant={
                        j.status === "succeeded" ? "success" : j.status === "failed" ? "destructive" : "outline"
                      }
                    >
                      {j.status}
                    </Badge>
                  </div>
                ))
              )}
            </CardContent>
          </Card>
        </div>

        <div className="space-y-6 lg:col-span-8">
          {!world ? (
            <Card>
              <CardContent className="p-10 text-center text-sm text-muted-foreground">
                {loadingWorld ? "Loading analysis…" : "Select an analysis from the list or search by ID."}
              </CardContent>
            </Card>
          ) : (
            <>
              <div className="grid gap-3 sm:grid-cols-4 text-xs">
                <div className="rounded-md border border-border bg-card p-3">
                  <div className="text-muted-foreground">Measurements</div>
                  <div className="mt-1 text-lg font-mono font-semibold">{measurements.length}</div>
                </div>
                <div className="rounded-md border border-border bg-card p-3">
                  <div className="text-muted-foreground">Observations</div>
                  <div className="mt-1 text-lg font-mono font-semibold">{observations.length}</div>
                </div>
                <div className="rounded-md border border-border bg-card p-3">
                  <div className="text-muted-foreground">Entities</div>
                  <div className="mt-1 text-lg font-mono font-semibold">{entities.length}</div>
                </div>
                <div className="rounded-md border border-border bg-card p-3">
                  <div className="text-muted-foreground">Event Hypotheses</div>
                  <div className="mt-1 text-lg font-mono font-semibold">{events.length}</div>
                </div>
              </div>

              <Card>
                <CardHeader>
                  <CardTitle className="flex items-center gap-2 text-base">
                    <LineChart className="h-4 w-4 text-signal" />
                    Measurements
                  </CardTitle>
                  <CardDescription>Every quantity carries its unit, uncertainty, and method.</CardDescription>
                </CardHeader>
                <CardContent>
                  {measurements.length === 0 ? (
                    <div className="text-xs text-muted-foreground">No measurements in this world model.</div>
                  ) : (
                    <div className="overflow-x-auto rounded-md border border-border">
                      <table className="w-full text-left text-xs">
                        <thead className="border-b border-border bg-muted/50 text-muted-foreground">
                          <tr>
                            <th className="px-3 py-2 font-medium">Quantity</th>
                            <th className="px-3 py-2 font-medium">Value</th>
                            <th className="px-3 py-2 font-medium">Uncertainty</th>
                            <th className="px-3 py-2 font-medium">Unit</th>
                            <th className="px-3 py-2 font-medium">Status</th>
                            <th className="px-3 py-2 font-medium">Method</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-border">
                          {measurements.map((m) => (
                            <tr key={m.id} className="hover:bg-muted/20">
                              <td className="px-3 py-2 font-medium">{m.quantity}</td>
                              <td className="px-3 py-2 font-mono">{formatValue(m.value)}</td>
                              <td className="px-3 py-2 font-mono text-muted-foreground">
                                {m.uncertainty ? `± ${formatValue(m.uncertainty)}` : "—"}
                              </td>
                              <td className="px-3 py-2 font-mono">{m.unit || "—"}</td>
                              <td className="px-3 py-2">
                                <Badge variant="outline">{m.status}</Badge>
                              </td>
                              <td className="px-3 py-2 text-muted-foreground">{m.method || "—"}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </CardContent>
              </Card>

              {events.length > 0 && (
                <Card>
                  <CardHeader>
                    <CardTitle className="text-base">Event Hypotheses</CardTitle>
                  </CardHeader>
                  <CardContent>
                    <div className="overflow-x-auto rounded-md border border-border">
                      <table className="w-full text-left text-xs">
                        <thead className="border-b border-border bg-muted/50 text-muted-foreground">
                          <tr>
                            <th className="px-3 py-2 font-medium">Event Type</th>
                            <th className="px-3 py-2 font-medium">Window</th>
                            <th className="px-3 py-2 font-medium">Confidence</th>
                            <th className="px-3 py-2 font-medium">Status</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-border">
                          {events.map((ev) => (
                            <tr key={ev.id}>
                              <td className="px-3 py-2 font-medium">{ev.event_type}</td>
                              <td className="px-3 py-2 font-mono">
                                {ev.start_time_s.toFixed(2)}s – {ev.end_time_s.toFixed(2)}s
                              </td>
                              <td className="px-3 py-2 font-mono">
                                {ev.confidence !== null ? `${(ev.confidence * 100).toFixed(0)}%` : "—"}
                              </td>
                              <td className="px-3 py-2">
                                <Badge variant="outline">{ev.event_status}</Badge>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </CardContent>
                </Card>
              )}

              {showRawJson && (
                <Card>
                  <CardHeader>
                    <CardTitle className="text-base">Raw World Envelope JSON</CardTitle>
                  </CardHeader>
                  <CardContent>
                    <pre className="max-h-96 overflow-auto rounded-md border border-border bg-muted/40 p-3 font-mono text-[11px]">
                      {JSON.stringify(world, null, 2)}
                    </pre>
                  </CardContent>
                </Card>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}

export default function AnalysisPage() {
  return (
    <Suspense fallback={<div className="text-sm text-muted-foreground">Loading Analysis Explorer…</div>}>
      <AnalysisContent />
    </Suspense>
  );
}
