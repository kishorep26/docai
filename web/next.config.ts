import type { NextConfig } from "next";

const SECURITY_HEADERS = [
  // 'self', not 'none': the PDF preview is an iframe of this same site.
  {
    key: "Content-Security-Policy",
    value: "frame-ancestors 'self'; base-uri 'self'; form-action 'self'",
  },
  { key: "X-Content-Type-Options", value: "nosniff" },
  { key: "Referrer-Policy", value: "strict-origin-when-cross-origin" },
  { key: "Permissions-Policy", value: "camera=(), microphone=(), geolocation=()" },
];

const nextConfig: NextConfig = {
  // The Docker image sets NEXT_OUTPUT=standalone for a minimal runtime; `next start` locally
  // and on Vercel use the default output.
  output: process.env.NEXT_OUTPUT === "standalone" ? "standalone" : undefined,
  poweredByHeader: false,
  headers: async () => [{ source: "/(.*)", headers: SECURITY_HEADERS }],
  // Sample documents are read from disk by the upload route handler, so they must be
  // bundled with that function (public/ files are otherwise only served by the CDN).
  outputFileTracingIncludes: {
    "/api/documents": ["./public/samples/**"],
  },
};

export default nextConfig;
