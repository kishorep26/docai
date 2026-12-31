"""Measure search quality and speed on the generated corpus.

    alembic upgrade head
    python -m evals.search_eval                      # everything; needs docai[embeddings]
    python -m evals.search_eval --no-dense           # no model download, lexical and hash only
    python -m evals.search_eval --docs 500 --noise-docs 0   # quick

It loads the corpus into the configured database under its own API key (other tenants'
"noise" documents under further keys), builds the index through the same code path the
worker uses, runs every query through each retrieval system, and removes everything it
added. It only touches rows it created, but its speed figures assume a database of its own.
Systems:

``postgres default``       plainto_tsquery (all words must match) ranked by ts_rank: what
                           the Postgres documentation leads to, as a baseline
``lexical``                this project's full-text retriever: any word may match, weighted
                           by rarity and by where it matched, plus the exact identifier match
``+ spelling correction``  the same, with unknown query words corrected against document names
``+ query reading``        the same, with type, amount and date conditions read out of the
                           query and applied as filters; this is GET /v1/search without an
                           embedding provider
``hash vectors``           nearest neighbours of a hashed character n-gram vector (no model)
``dense vectors``          nearest neighbours of a sentence embedding (bge-small, local)
``hybrid``                 lexical (with spelling correction) + vectors, fused by reciprocal
                           rank. "plain rank fusion" is the textbook version; the others put
                           documents containing every query word first. "full system" adds
                           query reading and is GET /v1/search with an embedding provider;
                           "through the vector index" is the same with the neighbours
                           taken from the HNSW index, as for a tenant too large for an
                           exact scan

It also measures how the nearest-neighbour query behaves under a tenant filter (exact scan
against the HNSW index at several settings), what a cached generic plan costs it, the effect
of a similarity floor, and how many structured queries are read into the intended filters.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import platform
import statistics
import time
import uuid
from collections import defaultdict
from collections.abc import Awaitable, Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import delete, func, insert, select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from docai.core.config import get_settings
from docai.core.security import generate_key, new_webhook_secret
from docai.db.models import ApiKey, Document, Job, JobStatus, SearchChunk
from docai.db.session import make_engine, make_sessionmaker
from docai.db.types import format_vector
from docai.search import retrieve
from docai.search.embeddings import Embedder, FastEmbedEmbedder, HashEmbedder
from docai.search.index import reindex
from docai.search.query import parse
from evals import search_metrics as metrics
from evals.search_corpus import Corpus, Doc, build

HERE = Path(__file__).parent
TODAY = date(2026, 12, 31)  # anchors relative dates; the queries only use absolute ones
K = 10
Sessions = async_sessionmaker[AsyncSession]
Ranker = Callable[[AsyncSession, str], Awaitable[list[uuid.UUID]]]


async def _tenant(sessions: Sessions, name: str) -> uuid.UUID:
    key = generate_key()
    async with sessions() as session:
        row = ApiKey(
            name=name,
            key_prefix=key.prefix,
            key_hash=key.hash,
            kind="standard",
            webhook_secret=new_webhook_secret(),
            rate_limit_per_minute=60,
        )
        session.add(row)
        await session.commit()
        return row.id


async def load_corpus(
    sessions: Sessions, tenant: uuid.UUID, docs: list[Doc]
) -> dict[str, uuid.UUID]:
    """Insert the documents as finished jobs, the state the pipeline leaves them in."""
    ids: dict[str, uuid.UUID] = {}
    for start in range(0, len(docs), 500):
        documents, jobs = [], []
        for doc in docs[start : start + 500]:
            document_id, job_id = uuid.uuid4(), uuid.uuid4()
            ids[doc.key] = job_id
            documents.append(
                {
                    "id": document_id,
                    "api_key_id": tenant,
                    "filename": doc.filename,
                    "content_type": "application/pdf",
                    "size_bytes": 1,
                    "sha256": hashlib.sha256(document_id.bytes).hexdigest(),
                    "storage_key": f"search-eval/{document_id}",
                    "page_count": 1,
                }
            )
            jobs.append(
                {
                    "id": job_id,
                    "api_key_id": tenant,
                    "document_id": document_id,
                    "status": JobStatus.completed,
                    "doc_type": doc.doc_type,
                    "result": {"doc_type": doc.doc_type, "data": doc.data},
                    "attempts": 1,
                    "max_attempts": 3,
                }
            )
        async with sessions() as session:
            await session.execute(insert(Document), documents)
            await session.execute(insert(Job), jobs)
            await session.commit()
    return ids


async def _cleanup(sessions: Sessions, tenants: list[uuid.UUID]) -> None:
    async with sessions() as session:
        for tenant in tenants:
            await session.execute(delete(Document).where(Document.api_key_id == tenant))
            await session.execute(delete(ApiKey).where(ApiKey.id == tenant))
        await session.commit()


async def _maintain(engine: AsyncEngine) -> None:
    async with engine.connect() as conn:
        auto = await conn.execution_options(isolation_level="AUTOCOMMIT")
        await auto.execute(text("VACUUM ANALYZE search_chunks"))


def postgres_default(tenant: uuid.UUID) -> Ranker:
    sql = text(
        "SELECT job_id FROM search_chunks, plainto_tsquery('english', :q) AS q "
        "WHERE api_key_id = :tenant AND tsv @@ q "
        "GROUP BY job_id ORDER BY max(ts_rank(tsv, q)) DESC, job_id LIMIT :k"
    )

    async def run(session: AsyncSession, query: str) -> list[uuid.UUID]:
        rows = await session.execute(sql, {"q": query, "tenant": tenant, "k": K})
        return [row[0] for row in rows]

    return run


def system(
    tenant: uuid.UUID,
    mode: str,
    embedder: Embedder | None,
    *,
    interpret: bool,
    min_similarity: float = 0.0,
    spelling: bool = True,
    complete_first: bool = True,
    exact_scan_max_chunks: int = 10_000,
) -> Ranker:
    scope = retrieve.Scope(tenant)

    async def run(session: AsyncSession, query: str) -> list[uuid.UUID]:
        result = await retrieve.search(
            session,
            scope,
            parse(query, TODAY, interpret=interpret),
            embedder=embedder,
            mode=mode,  # type: ignore[arg-type]
            limit=K,
            min_similarity=min_similarity,
            spelling=spelling,
            complete_first=complete_first,
            exact_scan_max_chunks=exact_scan_max_chunks,
        )
        return [hit.job_id for hit in result.hits]

    return run


def _index_only(ranker: Ranker) -> Ranker:
    """The same search with the planner kept from sorting the tenant's rows itself, so the
    nearest neighbours come from the vector index whatever the tenant's size."""

    async def run(session: AsyncSession, query: str) -> list[uuid.UUID]:
        await session.execute(text("SET LOCAL enable_sort = off"))
        return await ranker(session, query)

    return run


async def score(
    sessions: Sessions, corpus: Corpus, ids: dict[str, uuid.UUID], ranker: Ranker
) -> dict[str, Any]:
    per: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    latencies: list[float] = []
    async with sessions() as session:
        await ranker(session, corpus.queries[0].text)  # connect, plan, load the model
        await session.rollback()
        for query in corpus.queries:
            relevant = {ids[key]: gain for key, gain in query.relevant.items()}
            started = time.perf_counter()
            ranked = await ranker(session, query.text)
            latencies.append((time.perf_counter() - started) * 1000)
            await session.rollback()
            for bucket in (query.category, "all"):
                per[bucket]["ndcg"].append(metrics.ndcg(ranked, relevant, K))
                per[bucket]["mrr"].append(metrics.reciprocal_rank(ranked, relevant, K))
                per[bucket]["recall"].append(metrics.recall(ranked, relevant, K))
                per[bucket]["precision"].append(metrics.precision(ranked, relevant, K))
                per[bucket]["answered"].append(1.0 if ranked else 0.0)
                per[bucket]["returned"].append(float(len(ranked)))
    categories = {
        bucket: {name: round(statistics.fmean(values), 4) for name, values in scores.items()}
        | {"queries": len(scores["ndcg"])}
        for bucket, scores in per.items()
    }
    # The headline is the mean over categories, so a category with more queries does not
    # count for more.
    macro = statistics.fmean(v["ndcg"] for name, v in categories.items() if name != "all")
    return {
        "ndcg_macro": round(macro, 4),
        "categories": categories,
        "latency_ms": {
            "p50": round(metrics.percentile(latencies, 0.5), 2),
            "p95": round(metrics.percentile(latencies, 0.95), 2),
        },
    }


async def reading_accuracy(corpus: Corpus) -> dict[str, Any]:
    """Of the structured queries, how many are read into exactly the intended filters."""
    wrong = []
    structured = [q for q in corpus.queries if q.expect]
    for query in structured:
        read = parse(query.text, TODAY).describe()
        if any(read.get(name) != value for name, value in query.expect.items()):
            wrong.append({"query": query.text, "read": read, "expected": query.expect})
    return {
        "queries": len(structured),
        "correct": len(structured) - len(wrong),
        "wrong": wrong[:10],
    }


CANDIDATES = 100  # what one retriever is asked for before fusion


def _scan(plan: Any) -> str:
    """The scan at the bottom of an EXPLAIN (FORMAT JSON) plan, e.g. 'Index Scan (hnsw)'."""
    node = plan[0]["Plan"]
    while node.get("Plans"):
        node = node["Plans"][0]
    index = node.get("Index Name", "")
    kind = "hnsw" if "embedding" in index else "tenant" if index else ""
    return node["Node Type"] + (f" ({kind} index)" if kind else "")


async def _vector_index(
    sessions: Sessions, tenant: uuid.UUID, embedder: Embedder, queries: list[str]
) -> dict[str, Any]:
    """How the nearest-neighbour query behaves for one tenant's rows among everyone's.

    An HNSW index returns its nearest neighbours first; the tenant filter is applied to
    them afterwards. Each variant is compared with an exact scan of the tenant's rows.
    """
    vectors = [format_vector(v) for v in await embedder.embed(queries, "query")]
    sql = text(
        "SELECT id FROM search_chunks WHERE api_key_id = :tenant AND embedding IS NOT NULL "
        "ORDER BY embedding <=> CAST(:v AS vector) LIMIT :k"
    )
    custom = "SET LOCAL plan_cache_mode = force_custom_plan"
    # With sorting off, walking the vector index is the only plan that gives the order.
    index = ["SET LOCAL enable_sort = off", custom]
    once, more = (
        "SET LOCAL hnsw.iterative_scan = off",
        "SET LOCAL hnsw.iterative_scan = relaxed_order",
    )
    wide = max(200, min(CANDIDATES * 8, 1000))  # what retrieve.semantic sets

    def ef(n: int) -> str:
        return f"SET LOCAL hnsw.ef_search = {n}"

    variants: dict[str, list[str]] = {
        "exact scan of the tenant's rows (search, small tenant)": [
            custom,
            "SET LOCAL enable_indexscan = off",
        ],
        "planner's choice": [custom, more, ef(wide)],
        "planner's choice, cached generic plan": [
            "SET LOCAL plan_cache_mode = force_generic_plan",
            more,
            ef(wide),
        ],
        # pgvector's settings before 1.0, which turned iterative scans on by default.
        "vector index, one pass, ef_search 40 (pgvector's defaults before 1.0)": [
            *index,
            once,
            ef(40),
        ],
        f"vector index, one pass, ef_search {wide}": [*index, once, ef(wide)],
        "vector index, iterative scan, ef_search 40": [*index, more, ef(40)],
        f"vector index, iterative scan, ef_search {wide} (search, large tenant)": [
            *index,
            more,
            ef(wide),
        ],
    }
    out: dict[str, Any] = {"queries": len(queries), "asked_for": CANDIDATES}
    async with sessions() as session:
        total = await session.scalar(select(func.count()).select_from(SearchChunk))
        own = await session.scalar(
            select(func.count()).select_from(SearchChunk).where(SearchChunk.api_key_id == tenant)
        )
        out["tenant_chunks"] = own
        out["tenant_share_of_index"] = round((own or 0) / max(total or 1, 1), 4)
        exact: list[set[Any]] = []
        for vector in vectors:
            await session.execute(text("SET LOCAL enable_indexscan = off"))
            rows = await session.execute(sql, {"tenant": tenant, "v": vector, "k": CANDIDATES})
            exact.append({row[0] for row in rows})
            await session.rollback()
        for name, settings in variants.items():
            found, short, latencies, plan = [], 0, [], ""
            for i, (vector, truth) in enumerate(zip(vectors, exact, strict=True)):
                for statement in settings:
                    await session.execute(text(statement))
                params = {"tenant": tenant, "v": vector, "k": CANDIDATES}
                started = time.perf_counter()
                rows = [row[0] for row in await session.execute(sql, params)]
                latencies.append((time.perf_counter() - started) * 1000)
                if i == len(vectors) - 1:  # after the plan cache has settled
                    explained = await session.scalar(
                        text("EXPLAIN (FORMAT JSON) " + sql.text), params
                    )
                    plan = _scan(explained)
                await session.rollback()
                found.append(len(truth & set(rows)) / max(len(truth), 1))
                short += len(rows) < len(truth)
            out[name] = {
                "plan": plan,
                "recall_vs_exact": round(statistics.fmean(found), 4),
                "queries_returning_too_few": short,
                "p50_ms": round(metrics.percentile(latencies, 0.5), 2),
                "p95_ms": round(metrics.percentile(latencies, 0.95), 2),
            }
    return out


async def _plan_cache(
    sessions: Sessions, tenant: uuid.UUID, embedder: Embedder, queries: list[str]
) -> dict[str, Any]:
    """The nearest-neighbour query exactly as search issues it, under each plan cache mode.

    Search forces a custom plan. ``auto`` is Postgres's default: after five executions of a
    prepared statement it may switch to a plan made without the parameter values.
    """
    scope = retrieve.Scope(tenant)
    parsed = [parse(query, TODAY, interpret=False) for query in queries]
    out: dict[str, Any] = {"queries": len(queries), "asked_for": CANDIDATES}
    try:
        for mode in ("force_custom_plan", "auto", "force_generic_plan"):
            retrieve.PLAN_CACHE_MODE = mode
            latencies = []
            async with sessions() as session:
                for query in parsed:
                    started = time.perf_counter()
                    await retrieve.semantic(session, scope, query, embedder, CANDIDATES)
                    latencies.append((time.perf_counter() - started) * 1000)
                    await session.rollback()
            out[mode] = {
                "p50_ms": round(metrics.percentile(latencies, 0.5), 2),
                "p95_ms": round(metrics.percentile(latencies, 0.95), 2),
            }
    finally:
        retrieve.PLAN_CACHE_MODE = "force_custom_plan"
    return out


def _table(report: dict[str, Any]) -> str:
    categories = ["known_item", "entity", "structured", "item", "question", "typo", "concept"]
    lines = [
        "| System | " + " | ".join(categories) + " | mean | p50 ms | p95 ms |",
        "|---|" + "---:|" * (len(categories) + 3),
    ]
    for name, result in report["systems"].items():
        cells = [f"{result['categories'][c]['ndcg']:.2f}" for c in categories]
        latency = result["latency_ms"]
        lines.append(
            f"| {name} | " + " | ".join(cells) + f" | **{result['ndcg_macro']:.2f}** | "
            f"{latency['p50']:.1f} | {latency['p95']:.1f} |"
        )
    return "\n".join(lines)


async def run(args: argparse.Namespace) -> dict[str, Any]:
    settings = get_settings()
    engine = make_engine(args.database_url or settings.database_url)
    sessions = make_sessionmaker(engine)
    corpus = build(args.seed, args.docs)
    tenants: list[uuid.UUID] = []
    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "corpus": {
            "seed": args.seed,
            "documents": len(corpus.docs),
            "queries": len(corpus.queries),
        },
        "metric": f"nDCG@{K} per query category; 'mean' is the mean over categories",
        "systems": {},
    }
    try:
        async with sessions() as session:
            report["environment"] = {
                "postgres": (await session.scalar(text("SHOW server_version"))),
                "pgvector": await session.scalar(
                    text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
                ),
                "machine": f"{platform.machine()} {platform.system()}",
                "python": platform.python_version(),
            }
        tenant = await _tenant(sessions, f"search-eval-{uuid.uuid4().hex[:8]}")
        tenants.append(tenant)
        ids = await load_corpus(sessions, tenant, corpus.docs)
        small: uuid.UUID | None = None
        if args.noise_docs:
            # Other tenants, so that this tenant's rows are a fraction of the shared index.
            each = max(args.noise_docs // 5, 1)
            for i in range(5):
                other = await _tenant(sessions, f"search-eval-noise-{i}")
                tenants.append(other)
                filler = build(args.seed + 100 + i, each, queries=False)
                await load_corpus(sessions, other, filler.docs)
            small = await _tenant(sessions, "search-eval-small")
            tenants.append(small)
            few = build(args.seed + 200, max(args.docs // 10, 50), queries=False)
            await load_corpus(sessions, small, few.docs)

        async def index(embedder: Embedder | None, label: str) -> None:
            started = time.perf_counter()
            # Only the eval's own tenants: never rewrite index entries that were there before.
            counts = await reindex(sessions, embedder, api_key_ids=tenants)
            await _maintain(engine)
            seconds = time.perf_counter() - started
            report.setdefault("indexing", {})[label] = {
                "documents": sum(counts.values()),
                "seconds": round(seconds, 1),
                "documents_per_second": round(sum(counts.values()) / seconds, 1),
            }
            print(f"indexed with {label}: {counts} in {seconds:.0f}s", flush=True)

        async def measure(name: str, ranker: Ranker) -> None:
            report["systems"][name] = await score(sessions, corpus, ids, ranker)
            print(
                f"  {name}: mean nDCG@{K} {report['systems'][name]['ndcg_macro']:.3f}", flush=True
            )

        hashed = HashEmbedder()
        await index(hashed, "hash vectors")
        async with sessions() as session:
            chunks = await session.scalar(select(func.count()).select_from(SearchChunk))
            report["corpus"]["chunks_in_index_all_tenants"] = chunks
        await measure("postgres default (AND + ts_rank)", postgres_default(tenant))
        await measure("lexical", system(tenant, "lexical", None, interpret=False, spelling=False))
        await measure("+ spelling correction", system(tenant, "lexical", None, interpret=False))
        await measure("+ query reading", system(tenant, "lexical", None, interpret=True))
        await measure("hash vectors", system(tenant, "semantic", hashed, interpret=False))
        await measure("hybrid with hash vectors", system(tenant, "hybrid", hashed, interpret=True))
        report["plan_cache"] = await _plan_cache(
            sessions, tenant, hashed, [q.text for q in corpus.queries]
        )

        if not args.no_dense:
            dense = FastEmbedEmbedder(settings.embedding_model)
            await index(dense, f"dense vectors ({dense.name})")
            await measure("dense vectors", system(tenant, "semantic", dense, interpret=False))
            await measure(
                "hybrid, plain rank fusion",
                system(tenant, "hybrid", dense, interpret=True, complete_first=False),
            )
            await measure(
                "hybrid, no query reading", system(tenant, "hybrid", dense, interpret=False)
            )
            await measure("hybrid (full system)", system(tenant, "hybrid", dense, interpret=True))
            await measure(
                "hybrid, through the vector index",
                _index_only(
                    system(tenant, "hybrid", dense, interpret=True, exact_scan_max_chunks=0)
                ),
            )
            report["similarity_floor"] = {}
            for floor in (0.5, 0.6, 0.65, 0.7):
                scored = await score(
                    sessions,
                    corpus,
                    ids,
                    system(tenant, "hybrid", dense, interpret=True, min_similarity=floor),
                )
                report["similarity_floor"][str(floor)] = {
                    "ndcg_macro": scored["ndcg_macro"],
                    "precision": scored["categories"]["all"]["precision"],
                    "returned": scored["categories"]["all"]["returned"],
                }
            texts = [q.text for q in corpus.queries]
            report["vector_index"] = {
                "main_tenant": await _vector_index(sessions, tenant, dense, texts)
            }
            if small is not None:
                report["vector_index"]["small_tenant"] = await _vector_index(
                    sessions, small, dense, texts
                )
        report["query_reading"] = await reading_accuracy(corpus)
    finally:
        await _cleanup(sessions, tenants)
        await _maintain(engine)
        await engine.dispose()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--docs", type=int, default=3000, help="documents in the evaluated tenant")
    parser.add_argument("--noise-docs", type=int, default=15000, help="documents of other tenants")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--no-dense", action="store_true", help="skip the embedding model")
    parser.add_argument("--database-url", default=None, help="default: DOCAI_DATABASE_URL")
    parser.add_argument("--out", type=Path, default=HERE / "results" / "search.json")
    args = parser.parse_args()
    report = asyncio.run(run(args))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print()
    print(_table(report))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
