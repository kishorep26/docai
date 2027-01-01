"use client"; // Error boundaries must be Client Components

import { useEffect } from "react";

export default function PageError({ error, retry }: { error: unknown; retry: () => void }) {
  useEffect(() => {
    console.error(error);
  }, [error]);
  return (
    <main className="mx-auto max-w-7xl space-y-3 px-4 py-16">
      <h1 className="text-xl font-semibold">This page stopped working</h1>
      <p>Something went wrong while showing the page.</p>
      <button
        type="button"
        onClick={() => retry()}
        className="rounded bg-indigo-600 px-4 py-2 text-sm font-medium text-white"
      >
        Try again
      </button>
    </main>
  );
}
