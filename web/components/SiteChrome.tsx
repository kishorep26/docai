import Link from "next/link";
import { PORTFOLIO_URL, SOURCE_URL } from "@/lib/site";

const link = "underline underline-offset-2 hover:no-underline";

export function SiteHeader() {
  return (
    <header className="mx-auto flex max-w-7xl flex-wrap gap-x-4 gap-y-1 px-4 pt-4 text-sm">
      <Link href="/" className="mr-auto font-semibold">
        DocAI
      </Link>
      <a href={SOURCE_URL} className={link}>
        Source code
      </a>
      <a href={PORTFOLIO_URL} className={link}>
        Portfolio
      </a>
    </header>
  );
}

export function SiteFooter() {
  return (
    <footer className="mx-auto max-w-7xl px-4 pb-8 text-sm text-slate-600 dark:text-slate-400">
      <p className="border-t border-slate-200 pt-4 dark:border-slate-700">
        Made by Kishore Prashanth.{" "}
        <a href={SOURCE_URL} className={link}>
          Source code
        </a>
        ,{" "}
        <a href={`${SOURCE_URL}/blob/main/LICENSE`} className={link}>
          MIT licence
        </a>
        ,{" "}
        <a href={PORTFOLIO_URL} className={link}>
          portfolio
        </a>
        .
      </p>
    </footer>
  );
}
