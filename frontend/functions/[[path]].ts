/**
 * Cloudflare Pages Function — the static-export twin of next.config's rewrites.
 *
 * Static hosting has no Next server, so /v1/* and /health are relayed to the
 * Metron API here. Set METRON_API_ORIGIN in the Pages dashboard (Settings →
 * Variables) to the publicly reachable FastAPI host, e.g.
 * https://api.example.com or https://your-vps:8000.
 *
 * Assets take precedence over functions in Pages, so this only fires when no
 * static file matches (i.e. API traffic). Bodies are streamed through — the
 * Pages request limit (100 MB) is the only cap; keep clips below it.
 */

const API_PREFIXES = ["/v1/", "/health", "/health/"];

export async function onRequest(context: {
  request: Request;
  env: Record<string, string | undefined>;
}): Promise<Response> {
  const { request, env } = context;
  const url = new URL(request.url);
  const path = url.pathname;

  if (!API_PREFIXES.some((prefix) => path === prefix || path.startsWith(prefix))) {
    return new Response(JSON.stringify({ error: `no static asset and no API route for ${path}` }), {
      status: 404,
      headers: { "content-type": "application/json" },
    });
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
    const upstream = await fetch(`${origin}${path}${url.search}`, {
      method: request.method,
      headers,
      body: request.method === "GET" || request.method === "HEAD" ? undefined : request.body,
      redirect: "manual",
    });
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
