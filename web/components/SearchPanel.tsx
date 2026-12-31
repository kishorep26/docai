"use client";

import { useState } from "react";
import { searchDocuments, type SearchResponse } from "@/lib/api";
import { StatusBadge } from "./StatusBadge";

const EXAMPLES = ["invoices over $500", "inv 2144", "USB-C dock", "statements from Summit Savings"];

/** What the API took out of the query and applied as conditions, in words. */
function conditions(read: SearchResponse["interpreted"]): string[] {
  const out: string[] = [];
  if (read.doc_types.length) out.push(`type: ${read.doc_types.join(" or ").replaceAll("_", " ")}`);
  const unit = read.currency ? ` ${read.currency}` : "";
  if (read.amount_min !== null && read.amount_min === read.amount_max) {
    out.push(`amount: ${read.amount_min}${unit}`);
  } else {
    // The API turns "over 500" into a minimum of 500.01 and "under 20" into a maximum of
    // 19.99; say it the way it was asked.
    const cents = (value: number) => Math.round(value * 100) % 100;
    if (read.amount_min !== null) {
      out.push(
        cents(read.amount_min) === 1
          ? `amount over ${Math.round(read.amount_min * 100 - 1) / 100}${unit}`
          : `amount at least ${read.amount_min}${unit}`,
      );
    }
    if (read.amount_max !== null) {
      out.push(
        cents(read.amount_max) === 99
          ? `amount under ${Math.round(read.amount_max * 100 + 1) / 100}${unit}`
          : `amount at most ${read.amount_max}${unit}`,
      );
    }
    if (read.amount_min === null && read.amount_max === null && read.currency) {
      out.push(`currency: ${read.currency}`);
    }
  }
  if (read.date_from && read.date_to) out.push(`dated ${read.date_from} to ${read.date_to}`);
  else if (read.date_from) out.push(`dated ${read.date_from} or later`);
  else if (read.date_to) out.push(`dated ${read.date_to} or earlier`);
  for (const [typed, name] of Object.entries(read.corrections)) {
    out.push(`"${typed}" read as "${name}"`);
  }
  if (read.text) out.push(`words: ${read.text}`);
  return out;
}

/** The API marks matched words with **asterisks**; show them highlighted. */
function Snippet({ text }: { text: string }) {
  return (
    <>
      {text.split("**").map((part, i) =>
        i % 2 === 1 ? (
          <mark key={i} className="rounded bg-amber-200 px-0.5 text-inherit dark:bg-amber-800">
            {part}
          </mark>
        ) : (
          part
        ),
      )}
    </>
  );
}

export function SearchPanel({ onOpen }: { onOpen: (jobId: string) => void }) {
  const [query, setQuery] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<SearchResponse | null>(null);

  async function run(q: string) {
    const text = q.trim();
    if (!text) return;
    setQuery(text);
    setBusy(true);
    setError(null);
    try {
      setResult(await searchDocuments(text));
    } catch (e) {
      setResult(null);
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  const read = result ? conditions(result.interpreted) : [];
  return (
    <section className="space-y-3 rounded-lg border border-slate-200 p-4 dark:border-slate-700">
      <h2 className="text-sm font-semibold">Search your processed documents</h2>
      <form
        role="search"
        onSubmit={(e) => {
          e.preventDefault();
          void run(query);
        }}
        className="flex flex-wrap gap-2"
      >
        <input
          type="search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          maxLength={500}
          aria-label="Search query"
          placeholder="For example: invoices over $500 in March 2026"
          className="min-w-0 flex-1 rounded border border-slate-300 bg-transparent px-3 py-1.5 text-sm dark:border-slate-600"
        />
        <button
          type="submit"
          disabled={busy || !query.trim()}
          className="rounded bg-indigo-600 px-4 py-1.5 text-sm font-medium text-white disabled:opacity-50"
        >
          {busy ? "Searching..." : "Search"}
        </button>
      </form>
      <p className="flex flex-wrap items-center gap-2 text-xs text-slate-500">
        Run a few samples first, then try:
        {EXAMPLES.map((example) => (
          <button
            key={example}
            type="button"
            disabled={busy}
            onClick={() => void run(example)}
            className="rounded border border-slate-300 px-2 py-0.5 hover:bg-slate-50 disabled:opacity-50 dark:border-slate-600 dark:hover:bg-slate-900"
          >
            {example}
          </button>
        ))}
      </p>

      {error && (
        <p role="alert" className="text-sm text-rose-600">
          {error}
        </p>
      )}

      {result && (
        <div className="space-y-2 text-sm" aria-live="polite">
          <p className="text-xs text-slate-500">
            {result.hits.length === 0
              ? "No documents match."
              : `${result.hits.length} ${result.hits.length === 1 ? "document" : "documents"}.`}{" "}
            {read.length > 0 && <>Read as: {read.join("; ")}.</>}
          </p>
          {result.hits.length > 0 && (
            <ul className="divide-y divide-slate-200 rounded border border-slate-200 dark:divide-slate-700 dark:border-slate-700">
              {result.hits.map((hit) => (
                <li key={hit.job_id}>
                  <button
                    type="button"
                    onClick={() => onOpen(hit.job_id)}
                    className="block w-full space-y-1 p-3 text-left hover:bg-slate-50 dark:hover:bg-slate-900"
                  >
                    <span className="flex items-center gap-3">
                      <StatusBadge status={hit.status} />
                      <span className="truncate font-medium">{hit.party ?? hit.filename}</span>
                      <span className="ml-auto shrink-0 text-slate-500">
                        {[
                          hit.doc_type.replaceAll("_", " "),
                          hit.doc_date,
                          hit.amount !== null ? `${hit.amount} ${hit.currency ?? ""}`.trim() : null,
                        ]
                          .filter(Boolean)
                          .join(" · ")}
                      </span>
                    </span>
                    <span className="line-clamp-2 block text-xs text-slate-500">
                      <Snippet text={hit.snippet} />
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </section>
  );
}
