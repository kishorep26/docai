import type { Metadata } from "next";
import { App } from "@/components/App";
import { DESCRIPTION } from "@/lib/site";

// Rendered per request so server-only settings (operator mode, retention) are read at runtime.
export const dynamic = "force-dynamic";

export const metadata: Metadata = {
  alternates: { canonical: "/" },
  openGraph: {
    type: "website",
    siteName: "DocAI",
    title: "DocAI: documents to structured JSON",
    description: DESCRIPTION,
    url: "/",
  },
};

export default function Home() {
  const hours = Number(process.env.DOCAI_RETENTION_HOURS ?? 6);
  return <App operator={Boolean(process.env.DOCAI_OPERATOR_API_KEY)} retentionHours={hours} />;
}
