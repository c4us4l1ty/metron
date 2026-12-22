import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  reactStrictMode: true,
  // Video uploads are streamed through the Next proxy; the default 10MB
  // buffered-body cap silently truncated them (multipart framing broke and
  // the backend answered 500 / socket hang up). Real clips are far larger.
  experimental: {
    proxyClientMaxBodySize: "512mb",
  },
  // Proxy API calls through the Next server so the dashboard works on any
  // host (LAN, tunnel, preview) without CORS and without hard-coding a port.
  // Override with METRON_API_ORIGIN when the API lives elsewhere.
  async rewrites() {
    const backend = (process.env.METRON_API_ORIGIN || "http://127.0.0.1:8000").replace(/\/+$/, "");
    return [
      { source: "/v1/:path*", destination: `${backend}/v1/:path*` },
      { source: "/health", destination: `${backend}/health` },
      { source: "/health/:path*", destination: `${backend}/health/:path*` },
    ];
  },
};

export default nextConfig;
