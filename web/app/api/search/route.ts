import type { NextRequest } from "next/server";
import { currentSession } from "@/lib/server/session";
import { demoFetch, jsonError, relay } from "@/lib/server/upstream";

export const runtime = "nodejs";

/**
 * Search the documents this browser uploaded. The API scopes the demo key to the visitor
 * id; hits are also limited to the jobs in the signed cookie, the same rule every other
 * route here applies, so every result can be opened.
 */
export async function GET(request: NextRequest): Promise<Response> {
  const q = (request.nextUrl.searchParams.get("q") ?? "").trim();
  if (!q || q.length > 500) return jsonError(400, "Enter a search of 1 to 500 characters.");
  const session = await currentSession();
  const params = new URLSearchParams({ q, limit: "20" });
  const upstream = await demoFetch(`/v1/search?${params}`, session.visitor);
  if (!upstream.ok) return relay(upstream);
  const body = (await upstream.json()) as { hits?: { job_id: string }[] };
  const mine = new Set(session.jobs);
  return Response.json(
    { ...body, hits: (body.hits ?? []).filter((hit) => mine.has(hit.job_id)).slice(0, 10) },
    { headers: { "cache-control": "no-store", "x-content-type-options": "nosniff" } },
  );
}
