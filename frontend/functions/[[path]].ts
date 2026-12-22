/**
 * Cloudflare Pages Function — the static-export twin of next.config's rewrites.
 *
 * Static hosting has no Next server, so /v1/* and /health are relayed to the
 * Metron API here. Set METRON_API_ORIGIN in the Pages dashboard (Settings →
 * Variables) to the publicly reachable FastAPI host, e.g.
 * https://api.example.com or https://your-vps:8000.
 *
 * Pages serves static assets BEFORE functions, so this only fires when no
 * static file matches. If it ever answers a page path like `/`, that means
 * the deploy contains no assets at all (wrong output directory or a failed
 * build) — the response below says exactly that. Bodies are streamed
 * through; the Pages request limit (100 MB) is the only cap.
 */

const API_PREFIXES = ["/v1/", "/health", "/health/"];

function assetMissingPage(path: string): Response {
  // Browsers get a readable page; API clients get the same facts as JSON.
  const wantsJson = path.startsWith("/v1") || path.startsWith("/health");
  const payload = {
    error: "no static assets in this deployment",
    detail:
      `Pages invoked the proxy function for "${path}", which only happens when the site root has no files. ` +
      "Check Build settings: Build command = `npm run build:cf`, " +
      "Build output directory = `out` (relative to Root directory `frontend`, not `frontend/out`), " +
      "Root directory = `frontend`, NODE_VERSION = 20, and redeploy. " +
      "The deploy summary must show a non-zero asset count.",
    path,
  };
  if (wantsJson) {
    return new Response(JSON.stringify(payload), {
      status: 404,
      headers: { "content-type": "application/json" },
    });
  }
  const html = `<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Metron — deployment incomplete</title>
<style>
 body{margin:0;min-height:100vh;display:grid;place-items:center;background:#0b0b0d;color:#e5e5e5;
      font:15px/1.6 ui-sans-serif,system-ui,sans-serif}
 main{max-width:640px;padding:32px;border:1px solid rgba(255,255,255,.1);border-radius:16px;background:#111114}
 h1{font-size:18px;margin:0 0 8px} p{color:#a1a1aa;margin:8px 0}
 code{font-family:ui-monospace,monospace;background:rgba(255,255,255,.07);padding:1px 6px;border-radius:6px;font-size:13px}
 ol{padding-left:20px} li{margin:6px 0;color:#d4d4d8}
</style>
<main>
 <h1>Metron deployed, but no site files were uploaded</h1>
 <p>This response comes from the API proxy function — it only runs when
    Cloudflare finds <strong>no static asset</strong> for a page path.</p>
 <ol>
  <li>Build command: <code>npm run build:cf</code></li>
  <li>Build output directory: <code>out</code> (relative to the root directory — <em>not</em> <code>frontend/out</code>)</li>
  <li>Root directory: <code>frontend</code></li>
  <li>Environment variable: <code>NODE_VERSION</code> = <code>20</code></li>
  <li>Redeploy and confirm the build log shows
      <code>Generating static pages (15/15)</code> and the deploy summary shows assets &gt; 0</li>
 </ol>
 <p>Also set <code>METRON_API_ORIGIN</code> to your API's public URL so
    <code>/v1</code> calls can be relayed after the site loads.</p>
</main></html>`;
  return new Response(html, {
    status: 503,
    headers: { "content-type": "text/html; charset=utf-8" },
  });
}

export async function onRequest(context: {
  request: Request;
  env: Record<string, string | undefined>;
}): Promise<Response> {
  const { request, env } = context;
  const url = new URL(request.url);
  const path = url.pathname;

  if (!API_PREFIXES.some((prefix) => path === prefix || path.startsWith(prefix))) {
    return assetMissingPage(path);
  }

  const origin = (env.METRON_API_ORIGIN || "").trim().replace(/\/+$/, "");
  if (!origin) {
    return new Response(
      JSON.stringify({
        error: "METRON_API_ORIGIN is not set — add it in Cloudflare Pages → Settings → Variables",
      }),
      { status: 503, headers: { "content-type": "application/json" } },
    );
  }

  const headers = new Headers(request.headers);
  headers.delete("host");

  try {
    const init: RequestInit & { duplex?: "half" } = {
      method: request.method,
      headers,
      redirect: "manual",
    };
    if (request.method !== "GET" && request.method !== "HEAD") {
      // Stream the body straight through (Pages caps requests at 100 MB).
      // `duplex` is required by the fetch spec for stream bodies (enforced
      // by Node/undici; accepted by the Workers runtime).
      init.body = request.body;
      init.duplex = "half";
    }
    const upstream = await fetch(`${origin}${path}${url.search}`, init);
    const responseHeaders = new Headers(upstream.headers);
    responseHeaders.delete("content-encoding"); // body is passed through as-is
    return new Response(upstream.body, {
      status: upstream.status,
      statusText: upstream.statusText,
      headers: responseHeaders,
    });
  } catch (caught) {
    return new Response(
      JSON.stringify({
        error: `Metron API unreachable at ${origin}`,
        detail: caught instanceof Error ? caught.message : String(caught),
      }),
      { status: 502, headers: { "content-type": "application/json" } },
    );
  }
}
