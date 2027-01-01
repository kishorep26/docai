import type { Metadata } from "next";
import Link from "next/link";

export const metadata: Metadata = {
  title: "Page not found",
  description: "This address does not exist on the DocAI site.",
};

export default function NotFound() {
  return (
    <main className="mx-auto max-w-7xl space-y-2 px-4 py-16">
      <h1 className="text-xl font-semibold">Page not found</h1>
      <p>
        There is nothing at this address.{" "}
        <Link href="/" className="underline underline-offset-2">
          Go to the playground
        </Link>
        .
      </p>
    </main>
  );
}
