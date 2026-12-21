"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { ArrowRight, Film, Activity, LineChart, Server, RefreshCw } from "lucide-react";
import { api, getApiBase } from "@/lib/api";
import type { HealthResponse, ReadyResponse } from "@/lib/types";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";

export default function OverviewPage() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [ready, setReady] = useState<ReadyResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const loadStatus = async () => {
    setLoading(true);
    setError(null);
    try {
      const [h, r] = await Promise.all([
        api<HealthResponse>("/health"),
        api<ReadyResponse>("/ready").catch(() => null),
      ]);
      setHealth(h);
      setReady(r);
    } catch (err) {
      setHealth(null);
      setReady(null);
      setError(err instanceof Error ? err.message : "Could not connect to backend");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadStatus();
  }, []);

  return (
    <div className="space-y-8">
      <section className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between border-b border-border pb-6">
        <div className="space-y-2 max-w-2xl">
          <div className="flex items-center gap-2">
            <Badge variant="signal">Video Metrology Console</Badge>
            {health && <Badge variant="success">v{health.version}</Badge>}
          </div>
          <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight">
            Measure motion &amp; physical quantities from raw video.
          </h1>
          <p className="text-sm text-muted-foreground">
            Upload experimental clips, set spatial calibration and region-of-interest parameters, run the analysis
            pipeline, and inspect evidence-backed measurements with units and uncertainty.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <Button asChild variant="signal">
            <Link href="/lab">
              Open Video Lab
              <ArrowRight className="h-4 w-4" />
            </Link>
          </Button>
          <Button asChild variant="outline">
            <Link href="/media">Browse Media</Link>
          </Button>
        </div>
      </section>

      <section className="grid gap-4 md:grid-cols-3">
        <Card>
          <CardHeader>
            <div className="flex items-center justify-between">
              <Film className="h-5 w-5 text-signal" />
              <Badge variant="outline">Step 1</Badge>
            </div>
            <CardTitle className="pt-2">Upload &amp; Calibrate</CardTitle>
            <CardDescription>
              Upload MP4/MOV/AVI clips, configure pixel-to-meter scale, and pick a tracking preset in Video Lab.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <Link href="/lab" className="text-xs font-medium text-signal hover:underline inline-flex items-center gap-1">
              Go to Video Lab <ArrowRight className="h-3 w-3" />
            </Link>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <div className="flex items-center justify-between">
              <Activity className="h-5 w-5 text-signal" />
              <Badge variant="outline">Step 2</Badge>
            </div>
            <CardTitle className="pt-2">Manage Media Assets</CardTitle>
            <CardDescription>
              Inspect uploaded videos and audio streams, check frame rate, resolution, and duration metadata.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <Link href="/media" className="text-xs font-medium text-signal hover:underline inline-flex items-center gap-1">
              Open Media Library <ArrowRight className="h-3 w-3" />
            </Link>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <div className="flex items-center justify-between">
              <LineChart className="h-5 w-5 text-signal" />
              <Badge variant="outline">Step 3</Badge>
            </div>
            <CardTitle className="pt-2">Inspect Measurements</CardTitle>
            <CardDescription>
              Explore trajectories, world-model entities, event hypotheses, uncertainties, and downloadable artifacts.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <Link href="/analysis" className="text-xs font-medium text-signal hover:underline inline-flex items-center gap-1">
              View Analysis Explorer <ArrowRight className="h-3 w-3" />
            </Link>
          </CardContent>
        </Card>
      </section>

      <Card>
        <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-3">
          <div className="space-y-1">
            <CardTitle className="flex items-center gap-2 text-base">
              <Server className="h-4 w-4 text-muted-foreground" />
              Backend Diagnostics
            </CardTitle>
            <CardDescription>Target endpoint: {getApiBase()}</CardDescription>
          </div>
          <Button variant="outline" size="sm" onClick={() => void loadStatus()} disabled={loading}>
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </Button>
        </CardHeader>
        <CardContent>
          {error ? (
            <div className="rounded-md border border-warning/30 bg-warning/10 p-3 text-xs text-warning">
              {error} — Use the <strong>Endpoint</strong> button in the header to point Metron at your running FastAPI
              server.
            </div>
          ) : health ? (
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4 text-xs">
              <div className="rounded-md border border-border bg-muted/40 p-3">
                <div className="text-muted-foreground">Status</div>
                <div className="mt-1 font-mono font-medium text-success">{health.status}</div>
              </div>
              <div className="rounded-md border border-border bg-muted/40 p-3">
                <div className="text-muted-foreground">Schema Version</div>
                <div className="mt-1 font-mono font-medium">v{health.schema_version}</div>
              </div>
              <div className="rounded-md border border-border bg-muted/40 p-3">
                <div className="text-muted-foreground">Kernel Backend</div>
                <div className="mt-1 font-mono font-medium">{health.kernel_backend || "default"}</div>
              </div>
              <div className="rounded-md border border-border bg-muted/40 p-3">
                <div className="text-muted-foreground">Readiness</div>
                <div className="mt-1 font-mono font-medium">{ready ? ready.status : "checked"}</div>
              </div>
            </div>
          ) : (
            <div className="text-xs text-muted-foreground">Checking backend status…</div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
