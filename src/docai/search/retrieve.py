"""Retrieval: three ranked lists and their fusion.

* **lexical**: Postgres full-text search. Any query term may match (so a long question still
  finds something), and each term's contribution is weighted by how rare it is among the
  caller's documents, as in BM25. Postgres's own ``ts_rank`` has no such weighting, so
  "invoice" would count as much as "Northwind". A term found in a document's names (its
  vendor, say) counts ten times one found in its body. A query word that occurs in none of
  the caller's documents is checked against those names for a misspelling first.
* **semantic**: nearest neighbours of the query embedding (pgvector, cosine distance).
* **identifier**: exact match on the document's identifier (an invoice number), compared
  without case or punctuation.

Each list is collapsed from chunks to documents and the lists are merged with reciprocal
rank fusion, which needs no score calibration between retrievers: a document's score is the
sum of ``1 / (k + rank)`` over the lists it appears in.

Filters read from the query (type, amount, date, currency) and the caller's scope are
applied inside every retriever, not afterwards, so a filter never empties a result page
that should have had matches.
"""

from __future__ import annotations

import math
import re
import time
import uuid
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from decimal import Decimal
from typing import Any, Literal

from sqlalchemy import ARRAY, Float, String, bindparam, cast, func, literal, select, text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql.elements import ColumnElement

from docai.db.models import Document, Job, SearchChunk
from docai.db.types import format_vector
from docai.search.embeddings import Embedder, EmbeddingError
from docai.search.query import ParsedQuery

Mode = Literal["lexical", "semantic", "hybrid", "filter"]
RRF_K = 60


@dataclass(frozen=True)
class Scope:
    """Whose documents a search may see."""

    api_key_id: uuid.UUID
    #: Demo keys are shared by all visitors; each may only search their own uploads.
    visitor_id: str | None = None


@dataclass
class Hit:
    job_id: uuid.UUID
    score: float
    ranks: dict[str, int] = field(default_factory=dict)
    similarity: float | None = None
    chunk_id: uuid.UUID | None = None
    # Filled in by ``hydrate``.
    document_id: uuid.UUID | None = None
    filename: str = ""
    doc_type: str = ""
    status: str = ""
    party: str | None = None
    doc_date: date | None = None
    amount: Decimal | None = None
    currency: str | None = None
    snippet: str = ""


@dataclass
class SearchResult:
    mode: Mode
    hits: list[Hit]
    took_ms: float
    retrievers: dict[str, int]
    #: Set when the answer is not what was asked for (the embedding provider was down).
    degraded: str | None = None
    #: Query words replaced by the name they were taken to be a misspelling of.
    corrections: dict[str, str] = field(default_factory=dict)


def _filters(scope: Scope, query: ParsedQuery) -> list[ColumnElement[bool]]:
    c = SearchChunk
    clauses: list[ColumnElement[bool]] = [c.api_key_id == scope.api_key_id]
    if scope.visitor_id is not None:
        clauses.append(c.visitor_id == scope.visitor_id)
    if query.doc_types:
        clauses.append(c.doc_type.in_([t.value for t in query.doc_types]))
    if query.amount_min is not None:
        clauses.append(c.amount >= query.amount_min)
    if query.amount_max is not None:
        clauses.append(c.amount <= query.amount_max)
    if query.date_from is not None:
        clauses.append(c.doc_date >= query.date_from)
    if query.date_to is not None:
        clauses.append(c.doc_date <= query.date_to)
    if query.currency is not None:
        clauses.append(c.currency == query.currency)
    return clauses


def or_query(terms: Sequence[str]) -> str:
    """A ``to_tsquery`` expression matching any term. Terms are reduced to letters, digits
    and hyphens and quoted, so nothing in them is read as query syntax."""
    safe = [re.sub(r"[^a-z0-9-]", "", t.lower()).strip("-") for t in terms]
    return " | ".join(f"'{t}'" for t in safe if t)


def idf(total: int, containing: int) -> float:
    """BM25's inverse document frequency: near zero for a term in every document."""
    return math.log(1.0 + (total - containing + 0.5) / (containing + 0.5))


def _tenant(scope: Scope) -> list[ColumnElement[bool]]:
    clauses: list[ColumnElement[bool]] = [SearchChunk.api_key_id == scope.api_key_id]
    if scope.visitor_id is not None:
        clauses.append(SearchChunk.visitor_id == scope.visitor_id)
    return clauses


@dataclass(frozen=True)
class TermStatistics:
    """How common each query term is among the caller's chunks."""

    total: int
    containing: dict[str, int]

    def weight(self, term: str) -> float:
        return idf(self.total, self.containing.get(term, 0))


async def term_statistics(
    session: AsyncSession, scope: Scope, terms: Sequence[str]
) -> TermStatistics:
    """One count over the caller's chunks, then one index probe per term."""
    terms = [t for t in terms if or_query([t])]
    c = SearchChunk
    total = await session.scalar(select(func.count()).select_from(c).where(*_tenant(scope))) or 0
    if total == 0 or not terms:
        return TermStatistics(total, {})
    term = func.unnest(bindparam("terms", terms, type_=ARRAY(String))).column_valued("term")
    containing = (
        select(func.count())
        .select_from(c)
        .where(
            *_tenant(scope), c.tsv.op("@@")(func.to_tsquery("english", func.quote_literal(term)))
        )
        .scalar_subquery()
    )
    rows = await session.execute(select(term, containing))
    return TermStatistics(total, {row[0]: int(row[1]) for row in rows})


def edit_distance(a: str, b: str) -> int:
    """Insertions, deletions, substitutions and swaps of neighbours needed to turn ``a``
    into ``b`` (optimal string alignment)."""
    before: list[int] = []
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            best = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb))
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                best = min(best, before[j - 2] + 1)
            current.append(best)
        before, previous = previous, current
    return previous[-1]


#: Words shorter than this are not corrected: too many other words are one edit away.
MIN_CORRECTED_LENGTH = 4

# The words of the caller's document names that are trigram-similar to a query word.
_NAME_WORDS = text(
    """
    SELECT DISTINCT lower(w.word)
    FROM search_chunks AS c
    CROSS JOIN LATERAL regexp_split_to_table(c.title, '[^[:alnum:]]+') AS w(word)
    WHERE c.api_key_id = :tenant
      AND (CAST(:visitor AS text) IS NULL OR c.visitor_id = CAST(:visitor AS text))
      AND c.ordinal = 0
      AND CAST(:term AS text) <% c.title
      AND length(w.word) BETWEEN :low AND :high
    LIMIT 500
    """
)


async def correct_spelling(
    session: AsyncSession, scope: Scope, query: ParsedQuery, stats: TermStatistics
) -> dict[str, str]:
    """Replacements for query words that occur nowhere in the caller's documents.

    Candidates come from the trigram index over document names (vendors, merchants,
    people); the closest by edit distance wins, if it starts with the same letter and is
    one edit away (two for words of eight letters or more). The first letter is rarely the
    one mistyped, and requiring it keeps one real name from being "corrected" into another
    ("Northwind" into "Southwind"). Words in line items are not covered.
    """
    unknown = [
        t
        for t in query.terms
        if t.isalpha() and len(t) >= MIN_CORRECTED_LENGTH and stats.containing.get(t, 0) == 0
    ][:3]
    if not unknown or stats.total == 0:
        return {}
    # The index finds names sharing enough three-letter runs with the word; the default
    # threshold (0.6) would miss a word with two neighbouring letters swapped.
    await session.execute(text("SET LOCAL pg_trgm.word_similarity_threshold = 0.3"))
    corrections: dict[str, str] = {}
    for term in unknown:
        allowed = 1 if len(term) < 8 else 2
        rows = await session.execute(
            _NAME_WORDS,
            {
                "tenant": scope.api_key_id,
                "visitor": scope.visitor_id,
                "term": term,
                "low": len(term) - allowed,
                "high": len(term) + allowed,
            },
        )
        ranked = sorted(
            (edit_distance(term, candidate), candidate)
            for (candidate,) in rows
            if candidate and candidate[0] == term[0]
        )
        if ranked and ranked[0][0] <= allowed:
            corrections[term] = ranked[0][1]
    return corrections


async def lexical(
    session: AsyncSession,
    scope: Scope,
    query: ParsedQuery,
    limit: int,
    stats: TermStatistics | None = None,
) -> tuple[list[tuple[uuid.UUID, uuid.UUID, float]], set[uuid.UUID]]:
    """``(chunk_id, job_id, score)``, best first, and the documents that are complete
    matches: one passage contains every query word that occurs in the caller's documents
    at all. That set is empty unless most of the query's words are such words, so a query
    with one familiar word among unfamiliar ones does not count as matched by it."""
    terms = [t for t in query.terms if or_query([t])]
    if not terms:
        return [], set()
    c = SearchChunk
    stats = stats or await term_statistics(session, scope, terms)
    if stats.total == 0:
        return [], set()
    weights = [stats.weight(t) for t in terms]
    known = [t for t in terms if stats.containing.get(t, 0) > 0]

    weighted = (
        func.unnest(
            bindparam("terms", terms, type_=ARRAY(String)),
            bindparam("weights", weights, type_=ARRAY(Float)),
        )
        .table_valued("term", "weight")
        .render_derived(name="w")
    )
    # ts_rank counts a match in the names (weight A) ten times one in the body (weight D).
    # Normalisation 1 divides a term's rank by 1 + log(document length).
    score = (
        select(
            func.sum(
                weighted.c.weight
                * func.ts_rank(
                    c.tsv, func.to_tsquery("english", func.quote_literal(weighted.c.term)), 1
                )
            )
        )
        .select_from(weighted)
        .scalar_subquery()
    )
    every = (
        c.tsv.op("@@")(func.to_tsquery("english", " & ".join(f"'{t}'" for t in known)))
        if known and 2 * len(known) > len(terms)
        else literal(False)
    )
    rows = (
        await session.execute(
            select(c.id, c.job_id, score.label("score"), every.label("complete"))
            .where(
                *_filters(scope, query),
                c.tsv.op("@@")(func.to_tsquery("english", or_query(terms))),
            )
            .order_by(text("score DESC"), c.id)
            .limit(limit)
        )
    ).all()
    return [(r[0], r[1], float(r[2] or 0.0)) for r in rows], {r[1] for r in rows if r[3]}


async def semantic(
    session: AsyncSession,
    scope: Scope,
    query: ParsedQuery,
    embedder: Embedder,
    limit: int,
    *,
    iterative: bool = True,
    min_similarity: float = 0.0,
    exact_scan_max_chunks: int = 10_000,
    tenant_chunks: int | None = None,
) -> list[tuple[uuid.UUID, uuid.UUID, float]]:
    """``(chunk_id, job_id, cosine similarity)``, nearest first. ``tenant_chunks`` is the
    number of index entries the caller has, when it has already been counted."""
    if not query.text:
        return []
    vector = (await embedder.embed([query.text], "query"))[0]
    own = tenant_chunks
    if own is None:
        own = await session.scalar(
            select(func.count()).select_from(SearchChunk).where(*_tenant(scope))
        )
    settings = {"plan_cache_mode": PLAN_CACHE_MODE}
    if (own or 0) <= exact_scan_max_chunks:
        # Few enough rows to compare the query with every one of them: exact, and on the
        # eval corpus faster than the index once the tenant filter is counted. The planner
        # is left only the plans that start from the tenant's rows.
        settings["enable_indexscan"] = "off"
    else:
        # The index returns its nearest neighbours first and the tenant filter is applied
        # afterwards, so a single pass can come back with a handful of rows or none.
        # Iterative scans keep going until the LIMIT is met, and a wide candidate list keeps
        # what they find close to the true nearest. pgvector added them in 0.8 (off by
        # default) and turned them on by default in 1.0; set either way here, so the
        # behaviour does not depend on the server's version.
        settings["hnsw.ef_search"] = str(max(200, min(limit * 8, 1000)))
        if await _has_iterative_scan(session):
            settings["hnsw.iterative_scan"] = "relaxed_order" if iterative else "off"
    # One round trip; "true" makes each setting last for this transaction only.
    await session.execute(
        select(*(func.set_config(name, value, True) for name, value in settings.items()))
    )
    c = SearchChunk
    distance = c.embedding.op("<=>", return_type=Float)(
        cast(literal(format_vector(vector), String), c.embedding.type)
    )
    rows = await session.execute(
        select(c.id, c.job_id, distance.label("distance"))
        .where(
            *_filters(scope, query), c.embedding.is_not(None), c.embedding_model == embedder.name
        )
        # Ordered by the distance alone: with a second sort key the planner would not walk
        # the vector index. Ties are put in a fixed order below.
        .order_by(text("distance"))
        .limit(limit)
    )
    found = sorted(((float(r[2]), str(r[0]), r[0], r[1]) for r in rows), key=lambda r: r[:2])
    return [
        (chunk_id, job_id, 1.0 - distance)
        for distance, _, chunk_id, job_id in found
        if 1.0 - distance >= min_similarity
    ]


#: Postgres may switch a prepared statement to a generic plan, made without knowing the
#: tenant or the LIMIT. For the nearest-neighbour query that plan was 4 to 5 times slower
#: on the eval corpus ("plan_cache" in evals/results/search.json). Postgres's default kept
#: the fast plan there, but that rests on its cost estimate, and planning each time costs
#: far less than the slow plan does.
PLAN_CACHE_MODE = "force_custom_plan"

_iterative_scan: bool | None = None


async def _has_iterative_scan(session: AsyncSession) -> bool:
    """pgvector 0.8 added iterative index scans; an older server rejects the setting."""
    global _iterative_scan
    if _iterative_scan is None:
        version = await session.scalar(
            text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        )
        parts = [int(p) for p in re.findall(r"\d+", version or "")[:2]]
        _iterative_scan = len(parts) == 2 and tuple(parts) >= (0, 8)
    return _iterative_scan


async def by_identifier(
    session: AsyncSession, scope: Scope, query: ParsedQuery, limit: int
) -> list[tuple[uuid.UUID, uuid.UUID, float]]:
    if not query.identifiers:
        return []
    c = SearchChunk
    rows = await session.execute(
        select(c.id, c.job_id)
        .where(*_filters(scope, query), c.identifier.in_(query.identifiers), c.ordinal == 0)
        .order_by(c.doc_date.desc().nulls_last(), c.id)
        .limit(limit)
    )
    return [(r[0], r[1], 1.0) for r in rows]


async def by_filters(
    session: AsyncSession, scope: Scope, query: ParsedQuery, limit: int
) -> list[tuple[uuid.UUID, uuid.UUID, float]]:
    """A query with filters but no text: newest first."""
    c = SearchChunk
    rows = await session.execute(
        select(c.id, c.job_id)
        .where(*_filters(scope, query), c.ordinal == 0)
        .order_by(c.doc_date.desc().nulls_last(), c.amount.desc().nulls_last(), c.id)
        .limit(limit)
    )
    return [(r[0], r[1], 1.0) for r in rows]


def collapse(
    rows: Sequence[tuple[uuid.UUID, uuid.UUID, float]],
) -> list[tuple[uuid.UUID, uuid.UUID, float]]:
    """Chunks to documents: keep each document's best chunk, in rank order."""
    seen: set[uuid.UUID] = set()
    out = []
    for chunk_id, job_id, score in rows:
        if job_id not in seen:
            seen.add(job_id)
            out.append((chunk_id, job_id, score))
    return out


def fuse(
    lists: dict[str, Sequence[tuple[uuid.UUID, uuid.UUID, float]]],
    k: int = RRF_K,
    complete: Collection[uuid.UUID] = (),
) -> list[Hit]:
    """Reciprocal rank fusion over per-retriever document rankings, with two rules on top.

    Rank fusion only sees positions. Nearest-neighbour search fills its list for any query,
    so a document that merely appears in both lists (one common word, somewhere among the
    hundred nearest vectors) can outscore the one document that contains the invoice number
    the user typed. So:

    * documents in ``complete`` (they contain every query word that exists in the caller's
      documents) come before all others, in fused order among themselves;
    * equal scores go to the document with word evidence over one that is only a neighbour.
    """
    hits: dict[uuid.UUID, Hit] = {}
    for name, rows in lists.items():
        for rank, (chunk_id, job_id, score) in enumerate(rows, start=1):
            hit = hits.setdefault(job_id, Hit(job_id=job_id, score=0.0))
            hit.score += 1.0 / (k + rank)
            hit.ranks[name] = rank
            if name == "semantic":
                hit.similarity = round(score, 4)
            # Show the chunk that matched the user's words, if there is one.
            if hit.chunk_id is None or name == "lexical":
                hit.chunk_id = chunk_id

    def order(hit: Hit) -> tuple[bool, float, bool, int, str]:
        only_semantic = set(hit.ranks) == {"semantic"}
        return (
            hit.job_id not in complete,
            -hit.score,
            only_semantic,
            min(hit.ranks.values()),
            str(hit.job_id),
        )

    return sorted(hits.values(), key=order)


async def hydrate(session: AsyncSession, hits: list[Hit], query: ParsedQuery) -> None:
    """Load what a result shows: document, facets and a snippet around the matched words."""
    if not hits:
        return
    c = SearchChunk
    highlight = or_query(query.terms)
    snippet: Any = func.left(c.text, 240)
    if highlight:
        snippet = func.ts_headline(
            "english",
            c.text,
            func.to_tsquery("english", highlight),
            "MaxFragments=2, MaxWords=18, MinWords=6, StartSel=**, StopSel=**",
        )
    rows = await session.execute(
        select(
            c.id,
            c.doc_type,
            c.status,
            c.party,
            c.doc_date,
            c.amount,
            c.currency,
            snippet,
            Job.document_id,
            Document.filename,
        )
        .join(Job, Job.id == c.job_id)
        .join(Document, Document.id == Job.document_id)
        .where(c.id.in_([h.chunk_id for h in hits if h.chunk_id is not None]))
    )
    by_chunk = {row[0]: row for row in rows}
    for hit in hits:
        row = by_chunk.get(hit.chunk_id) if hit.chunk_id else None
        if row is None:
            continue
        (
            _,
            hit.doc_type,
            hit.status,
            hit.party,
            hit.doc_date,
            hit.amount,
            hit.currency,
            hit.snippet,
            hit.document_id,
            hit.filename,
        ) = row


async def search(
    session: AsyncSession,
    scope: Scope,
    query: ParsedQuery,
    *,
    embedder: Embedder | None,
    mode: Literal["auto", "lexical", "semantic", "hybrid"] = "auto",
    limit: int = 10,
    candidates: int = 100,
    iterative_scan: bool = True,
    min_similarity: float = 0.0,
    spelling: bool = True,
    complete_first: bool = True,
    exact_scan_max_chunks: int = 10_000,
) -> SearchResult:
    started = time.perf_counter()
    if mode == "auto":
        mode = "hybrid" if embedder is not None else "lexical"
    if mode in ("semantic", "hybrid") and embedder is None:
        raise ValueError("semantic search needs an embedding provider (DOCAI_EMBEDDING_PROVIDER)")

    lists: dict[str, Sequence[tuple[uuid.UUID, uuid.UUID, float]]] = {}
    used: Mode = mode
    degraded: str | None = None
    corrections: dict[str, str] = {}
    complete: set[uuid.UUID] = set()
    counted: int | None = None
    if not query.terms:
        # Nothing to rank by: the filters are the whole query.
        used = "filter"
        lists["filter"] = await by_filters(session, scope, query, limit)
    else:
        if mode in ("lexical", "hybrid"):
            stats = await term_statistics(session, scope, query.terms)
            if spelling:
                corrections = await correct_spelling(session, scope, query, stats)
            if corrections:
                query = replace(
                    query,
                    terms=tuple(dict.fromkeys(corrections.get(t, t) for t in query.terms)),
                    text=" ".join(corrections.get(w.lower(), w) for w in query.text.split()),
                )
                stats = await term_statistics(session, scope, query.terms)
            counted = stats.total
            found, complete = await lexical(session, scope, query, candidates, stats)
            lists["lexical"] = collapse(found)
            lists["identifier"] = collapse(await by_identifier(session, scope, query, candidates))
        if mode in ("semantic", "hybrid"):
            assert embedder is not None
            try:
                lists["semantic"] = collapse(
                    await semantic(
                        session,
                        scope,
                        query,
                        embedder,
                        candidates,
                        iterative=iterative_scan,
                        min_similarity=min_similarity,
                        exact_scan_max_chunks=exact_scan_max_chunks,
                        tenant_chunks=counted,
                    )
                )
            except EmbeddingError as exc:
                if mode == "semantic":
                    raise
                # Hybrid search without its embedding provider is still lexical search.
                used, degraded = "lexical", f"embedding provider unavailable: {exc}"
    hits = fuse(
        {name: rows for name, rows in lists.items() if rows},
        complete=complete if complete_first else (),
    )[:limit]
    await hydrate(session, hits, query)
    return SearchResult(
        mode=used,
        hits=hits,
        took_ms=round((time.perf_counter() - started) * 1000, 1),
        retrievers={name: len(rows) for name, rows in lists.items()},
        degraded=degraded,
        corrections=corrections,
    )
