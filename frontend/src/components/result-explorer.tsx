"use client";

import * as React from "react";
import { JsonBlock } from "@/components/json-block";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { formatNumber, formatTime } from "@/lib/utils";
import { SeriesPlot } from "@/components/series-plot";

type AnyRecord = Record<string, unknown>;

function asRecord(value: unknown): AnyRecord | null {
  return value && typeof value === "object" && !Array.isArray(value) ? (value as AnyRecord) : null;
}

function asArray(value: unknown): AnyRecord[] {
  if (!Array.isArray(value)) return [];
  return value.map((item) => asRecord(item) ?? { value: item });
}

function statusVariant(status: unknown): "default" | "success" | "warning" | "destructive" | "muted" {
  const text = String(status ?? "").toLowerCase();
  if (["confirmed", "quantified", "estimated", "calibrated_estimate", "succeeded"].includes(text)) return "success";
  if (["provisional", "indeterminate"].includes(text)) return "warning";
  if (["failed", "invalid", "rejected"].includes(text)) return "destructive";
  return "muted";
}

function formatVector(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map((entry) => formatNumber(entry)).join(", ")}]`;
  return formatNumber(value);
}

export function summarizeEnvelope(value: unknown) {
  const record = asRecord(value);
  const worldModel = asRecord(record?.world_model);
  const measurements = asArray(worldModel?.measurements ?? record?.measurements);
  const events = asArray(worldModel?.event_hypotheses ?? record?.events);
  const observations = asArray(worldModel?.observations ?? record?.observations);
  const warnings = Array.isArray(record?.warnings) ? (record!.warnings as unknown[]) : [];
  return { record, worldModel, measurements, events, observations, warnings };
}

export function ResultExplorer({
  value,
  title = "Result",
  defaultTab = "measurements",
}: {
  value: unknown;
  title?: string;
  defaultTab?: string;
}) {
  const { record, measurements, events, observations, warnings } = summarizeEnvelope(value);
  const entities = asArray((asRecord(record?.world_model)?.entities) ?? record?.entities);
  const models = asArray(record?.models);
  const limitations = Array.isArray(record?.limitations) ? (record.limitations as unknown[]) : [];

  if (!record) {
    return <JsonBlock value={value} />;
  }

  return (
    <Card>
      <CardHeader className="flex-row items-center justify-between gap-2">
        <div>
          <CardTitle className="text-base">{title}</CardTitle>
          <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
            {typeof record.analysis_id === "string" && (
              <span className="font-mono">{record.analysis_id}</span>
            )}
            {typeof record.schema_version === "number" && (
              <Badge variant="muted">schema v{record.schema_version}</Badge>
            )}
            {typeof record.result_kind === "string" && <Badge variant="muted">{record.result_kind}</Badge>}
            {typeof record.domain === "string" && <Badge variant="default">{record.domain}</Badge>}
            {typeof record.operation === "string" && <Badge variant="outline">{record.operation}</Badge>}
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-1.5 text-xs">
          <Badge variant="muted">{measurements.length} measurements</Badge>
          <Badge variant="muted">{events.length} events</Badge>
          <Badge variant="muted">{observations.length} obs</Badge>
        </div>
      </CardHeader>
      <CardContent>
        {warnings.length > 0 && (
          <div className="mb-4 rounded-lg border border-amber-500/30 bg-amber-500/5 p-3 text-xs text-amber-300">
            <div className="mb-1 font-semibold">Warnings</div>
            <ul className="list-disc space-y-1 pl-4">
              {warnings.map((warning, index) => (
                <li key={index}>{typeof warning === "string" ? warning : JSON.stringify(warning)}</li>
              ))}
            </ul>
          </div>
        )}
        <Tabs defaultValue={defaultTab}>
          <TabsList className="flex-wrap">
            <TabsTrigger value="measurements">Measurements</TabsTrigger>
            <TabsTrigger value="events">Events & hypotheses</TabsTrigger>
            <TabsTrigger value="observations">Observations</TabsTrigger>
            {entities.length > 0 && <TabsTrigger value="entities">Entities</TabsTrigger>}
            {models.length > 0 && <TabsTrigger value="models">Models</TabsTrigger>}
            <TabsTrigger value="plot">Plot</TabsTrigger>
            <TabsTrigger value="raw">Raw JSON</TabsTrigger>
          </TabsList>

          <TabsContent value="measurements">
            {measurements.length === 0 ? (
              <p className="text-sm text-muted-foreground">No measurements in this result.</p>
            ) : (
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>ID / quantity</TableHead>
                    <TableHead>Value</TableHead>
                    <TableHead>Uncertainty</TableHead>
                    <TableHead>Unit</TableHead>
                    <TableHead>Status</TableHead>
                    <TableHead>Method</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {measurements.map((measurement, index) => (
                    <TableRow key={String(measurement.id ?? index)}>
                      <TableCell>
                        <div className="font-mono text-xs">{String(measurement.id ?? "—")}</div>
                        <div className="text-[11px] text-muted-foreground">{String(measurement.quantity ?? "")}</div>
                      </TableCell>
                      <TableCell className="font-mono text-xs">{formatVector(measurement.value)}</TableCell>
                      <TableCell className="font-mono text-xs">{formatVector(measurement.uncertainty)}</TableCell>
                      <TableCell className="text-xs">{String(measurement.unit ?? "—")}</TableCell>
                      <TableCell className="space-y-1">
                        <Badge variant={statusVariant(measurement.status)}>{String(measurement.status ?? "—")}</Badge>
                        {measurement.event_status ? (
                          <div>
                            <Badge variant={statusVariant(measurement.event_status)}>
                              {String(measurement.event_status)}
                            </Badge>
                          </div>
                        ) : null}
                      </TableCell>
                      <TableCell className="max-w-[180px] font-mono text-[11px] break-words text-muted-foreground">
                        {String(measurement.method ?? "—")}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            )}
          </TabsContent>

          <TabsContent value="events">
            {events.length === 0 ? (
              <p className="text-sm text-muted-foreground">No events or hypotheses in this result.</p>
            ) : (
              <div className="space-y-3">
                {events.map((event, index) => (
                  <div key={String(event.id ?? index)} className="rounded-lg border p-3">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono text-xs font-semibold">{String(event.id ?? index)}</span>
                      <Badge variant="outline">{String(event.event_type ?? "event")}</Badge>
                      <Badge variant={statusVariant(event.event_status ?? event.status)}>
                        {String(event.event_status ?? event.status ?? "unknown")}
                      </Badge>
                      {typeof event.start_time_s === "number" && (
                        <span className="font-mono text-xs text-muted-foreground">
                          {formatNumber(event.start_time_s)}s → {formatNumber(event.end_time_s)}s
                        </span>
                      )}
                    </div>
                    <JsonBlock value={event} maxHeight="14rem" actions={false} filename={`${String(event.id ?? "event")}.json`} />
                  </div>
                ))}
              </div>
            )}
          </TabsContent>

          <TabsContent value="observations">
            {observations.length === 0 ? (
              <p className="text-sm text-muted-foreground">No observations in this result.</p>
            ) : (
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>ID</TableHead>
                    <TableHead>Source</TableHead>
                    <TableHead>Time / index</TableHead>
                    <TableHead>X</TableHead>
                    <TableHead>Y</TableHead>
                    <TableHead>Frame</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {observations.slice(0, 1000).map((observation, index) => {
                    const coords = Array.isArray(observation.coordinates)
                      ? (observation.coordinates as unknown[])
                      : null;
                    const time =
                      typeof observation.timestamp_s === "number"
                        ? `${formatNumber(observation.timestamp_s)} s`
                        : observation.index !== undefined
                          ? `#${String(observation.index)}`
                          : "—";
                    return (
                      <TableRow key={String(observation.id ?? index)}>
                        <TableCell className="font-mono text-xs">{String(observation.id ?? index)}</TableCell>
                        <TableCell className="text-xs">{String(observation.source_id ?? "input")}</TableCell>
                        <TableCell className="font-mono text-xs">{time}</TableCell>
                        <TableCell className="font-mono text-xs">
                          {formatNumber(coords ? coords[0] : observation.x)}
                        </TableCell>
                        <TableCell className="font-mono text-xs">
                          {formatNumber(coords ? coords[1] : observation.y)}
                        </TableCell>
                        <TableCell className="text-xs text-muted-foreground">
                          {String(observation.coordinate_frame ?? observation.unit ?? "—")}
                        </TableCell>
                      </TableRow>
                    );
                  })}
                </TableBody>
              </Table>
            )}
            {observations.length > 1000 && (
              <p className="mt-2 text-xs text-muted-foreground">
                Showing first 1000 of {observations.length} observations. Use raw JSON for all rows.
              </p>
            )}
          </TabsContent>

          {entities.length > 0 && (
            <TabsContent value="entities">
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>ID</TableHead>
                    <TableHead>Type</TableHead>
                    <TableHead>Label</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {entities.map((entity, index) => (
                    <TableRow key={String(entity.id ?? index)}>
                      <TableCell className="font-mono text-xs">{String(entity.id ?? "—")}</TableCell>
                      <TableCell className="text-xs">{String(entity.entity_type ?? "—")}</TableCell>
                      <TableCell className="text-xs">{String(entity.label ?? "—")}</TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </TabsContent>
          )}

          {models.length > 0 && (
            <TabsContent value="models">
              <div className="space-y-3">
                {models.map((model, index) => (
                  <div key={String(model.id ?? model.name ?? index)} className="rounded-lg border p-3">
                    <div className="mb-2 text-sm font-medium">{String(model.name ?? model.id ?? `model ${index}`)}</div>
                    <JsonBlock value={model} maxHeight="16rem" actions={false} />
                  </div>
                ))}
              </div>
            </TabsContent>
          )}

          <TabsContent value="plot">
            <SeriesPlot result={value} />
            {limitations.length > 0 && (
              <ul className="mt-3 list-disc space-y-1 pl-5 text-xs text-muted-foreground">
                {limitations.map((entry, index) => (
                  <li key={index}>{String(entry)}</li>
                ))}
              </ul>
            )}
          </TabsContent>

          <TabsContent value="raw">
            <JsonBlock value={value} maxHeight="36rem" />
            {record.generated_at ? (
              <p className="mt-2 text-[11px] text-muted-foreground">
                Generated: {formatTime(typeof record.generated_at === "number" ? record.generated_at : Date.parse(String(record.generated_at)) / 1000)}
              </p>
            ) : null}
          </TabsContent>
        </Tabs>
      </CardContent>
    </Card>
  );
}
