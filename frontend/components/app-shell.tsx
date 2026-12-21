"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { Activity, Film, Gauge, LineChart, Settings2, CheckCircle2, AlertCircle } from "lucide-react";
import { api, getApiBase, getApiKey, setApiBase, setApiKey } from "@/lib/api";
import type { HealthResponse } from "@/lib/types";
import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";

const NAV_ITEMS = [
  { href: "/", label: "Overview", icon: Gauge },
  { href: "/lab", label: "Video Lab", icon: Film },
  { href: "/media", label: "Media", icon: Activity },
  { href: "/analysis", label: "Analysis", icon: LineChart },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [baseInput, setBaseInput] = useState("");
  const [keyInput, setKeyInput] = useState("");

  const checkHealth = async () => {
    try {
      const data = await api<HealthResponse>("/health");
      setHealth(data);
      setHealthError(null);
    } catch (err) {
      setHealth(null);
      setHealthError(err instanceof Error ? err.message : "Offline");
    }
  };

  useEffect(() => {
    setBaseInput(getApiBase());
    setKeyInput(getApiKey());
    void checkHealth();
  }, []);

  const handleSaveSettings = (e: React.FormEvent) => {
    e.preventDefault();
    setApiBase(baseInput);
    setApiKey(keyInput);
    setSettingsOpen(false);
    void checkHealth();
  };

  return (
    <div className="min-h-screen flex flex-col bg-background text-foreground">
      <header className="sticky top-0 z-40 border-b border-border bg-background/90 backdrop-blur">
        <div className="mx-auto flex h-14 max-w-7xl items-center justify-between px-4 sm:px-6">
          <div className="flex items-center gap-6">
            <Link href="/" className="flex items-center gap-2.5 font-semibold tracking-tight">
              <span className="flex h-7 w-7 items-center justify-center rounded-md bg-signal-muted border border-signal/40 text-signal font-mono text-sm">
                M
              </span>
              <span className="text-base">Metron</span>
            </Link>

            <nav className="hidden md:flex items-center gap-1">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = item.href === "/" ? pathname === "/" : pathname.startsWith(item.href);
                return (
                  <Link
                    key={item.href}
                    href={item.href}
                    className={cn(
                      "flex items-center gap-1.5 rounded-md px-3 py-1.5 text-sm transition-colors",
                      active
                        ? "bg-accent text-accent-foreground font-medium"
                        : "text-muted-foreground hover:text-foreground hover:bg-accent/50",
                    )}
                  >
                    <Icon className="h-3.5 w-3.5" />
                    {item.label}
                  </Link>
                );
              })}
            </nav>
          </div>

          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => void checkHealth()}
              title={healthError || `Connected to ${getApiBase()}`}
              className="flex items-center gap-1.5 rounded-full border border-border bg-card px-2.5 py-1 text-xs text-muted-foreground hover:text-foreground transition-colors cursor-pointer"
            >
              {health ? (
                <>
                  <CheckCircle2 className="h-3.5 w-3.5 text-success" />
                  <span className="hidden sm:inline">API Online</span>
                </>
              ) : (
                <>
                  <AlertCircle className="h-3.5 w-3.5 text-warning" />
                  <span className="hidden sm:inline">API Offline</span>
                </>
              )}
            </button>

            <Button
              variant="outline"
              size="sm"
              onClick={() => setSettingsOpen((prev) => !prev)}
              aria-expanded={settingsOpen}
            >
              <Settings2 className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Endpoint</span>
            </Button>
          </div>
        </div>

        <nav className="flex md:hidden border-t border-border px-4 py-1.5 gap-1 overflow-x-auto">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = item.href === "/" ? pathname === "/" : pathname.startsWith(item.href);
            return (
              <Link
                key={item.href}
                href={item.href}
                className={cn(
                  "flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs whitespace-nowrap transition-colors",
                  active ? "bg-accent text-accent-foreground font-medium" : "text-muted-foreground",
                )}
              >
                <Icon className="h-3.5 w-3.5" />
                {item.label}
              </Link>
            );
          })}
        </nav>

        {settingsOpen && (
          <div className="border-t border-border bg-card px-4 py-4 sm:px-6">
            <form onSubmit={handleSaveSettings} className="mx-auto flex max-w-7xl flex-col sm:flex-row items-end gap-3">
              <div className="w-full sm:flex-1 space-y-1.5">
                <Label htmlFor="metron-api-base">Backend API URL</Label>
                <Input
                  id="metron-api-base"
                  value={baseInput}
                  onChange={(e) => setBaseInput(e.target.value)}
                  placeholder="http://localhost:8000"
                />
              </div>
              <div className="w-full sm:w-64 space-y-1.5">
                <Label htmlFor="metron-api-key">API Key (optional)</Label>
                <Input
                  id="metron-api-key"
                  type="password"
                  value={keyInput}
                  onChange={(e) => setKeyInput(e.target.value)}
                  placeholder="X-API-Key"
                />
              </div>
              <div className="flex items-center gap-2">
                <Button type="submit" variant="signal" size="sm">
                  Save &amp; Test
                </Button>
                <Button type="button" variant="ghost" size="sm" onClick={() => setSettingsOpen(false)}>
                  Cancel
                </Button>
              </div>
            </form>
          </div>
        )}
      </header>

      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6">{children}</main>
    </div>
  );
}
