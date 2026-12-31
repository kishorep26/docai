"""Keep the search index in step with the jobs table.

The index is derived data, rebuilt from ``jobs.result``. It is written after the job's own
transaction has committed, and embedding a document may take a network call, so two things
need care:

* The job can change while its chunks are being embedded (a reviewer corrects it). The
  chunks are therefore written under a lock on the job row, and only if the job still has
  the content they were built from; otherwise the build starts over.
* Indexing can fail after the job has succeeded. That never fails the job: the document is
  just not searchable (or shows its previous content) until a repair pass picks it up. The
  worker runs one every few minutes and the daily sweep runs one in serverless mode. If
  only the embedding fails, the chunks are stored without vectors, so lexical search works
  at once and the repair pass adds the vectors later.

Every chunk records the job's ``updated_at`` it was built from. A job whose chunks carry a
different value, or the wrong embedding model, or that has no chunks at all, is what the
repair pass looks for; that is one query, with no need to read and hash every job.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

import structlog
from sqlalchemy import delete, exists, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from docai.db.models import Document, Job, JobStatus, SearchChunk
from docai.schemas.documents import DocType
from docai.search import text
from docai.search.embeddings import Embedder, EmbeddingError, Kind

log = structlog.get_logger()

INDEXABLE = (JobStatus.completed, JobStatus.needs_review)
#: Part of every content hash. Raise it when ``text.build`` changes what it produces, and
#: ``docai reindex`` will rebuild every entry.
INDEX_VERSION = 1
Outcome = Literal["indexed", "unchanged", "removed", "gone", "conflict"]
NO_EMBEDDING = "-"


@dataclass(frozen=True)
class _Snapshot:
    job_id: uuid.UUID
    api_key_id: uuid.UUID
    visitor_id: str | None
    status: JobStatus
    doc_type: DocType | None
    data: dict[str, Any] | None
    filename: str
    #: Not part of equality: two snapshots are the same if their content is.
    updated_at: datetime = field(compare=False)

    @property
    def indexable(self) -> bool:
        return self.status in INDEXABLE and self.doc_type is not None and self.data is not None

    def content_hash(self, embedding: str) -> str:
        blob = json.dumps(
            [INDEX_VERSION, self.status.value, self.doc_type, self.data, self.filename, embedding],
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(blob.encode()).hexdigest()


async def _load(
    session: AsyncSession, job_id: uuid.UUID, *, lock: bool = False
) -> _Snapshot | None:
    query = select(
        Job.api_key_id,
        Job.visitor_id,
        Job.status,
        Job.doc_type,
        Job.result,
        Job.document_id,
        Job.updated_at,
    ).where(Job.id == job_id)
    if lock:
        query = query.with_for_update()
    row = (await session.execute(query)).one_or_none()
    if row is None:
        return None
    filename = await session.scalar(select(Document.filename).where(Document.id == row[5]))
    result = row[4] if isinstance(row[4], dict) else {}
    data = result.get("data")
    try:
        doc_type = DocType(row[3]) if row[3] else None
    except ValueError:
        doc_type = None
    return _Snapshot(
        job_id=job_id,
        api_key_id=row[0],
        visitor_id=row[1],
        status=row[2],
        doc_type=doc_type,
        data=data if isinstance(data, dict) else None,
        filename=filename or "",
        updated_at=row[6],
    )


async def index_job(
    sessionmaker: async_sessionmaker[AsyncSession], job_id: uuid.UUID, embedder: Embedder | None
) -> Outcome:
    """Bring one job's chunks up to date. Safe to call at any time, any number of times."""
    for _ in range(3):
        async with sessionmaker() as session:
            snap = await _load(session, job_id)
            if snap is None:
                return "gone"  # the job's chunks went with it (ON DELETE CASCADE)
            if not snap.indexable:
                await session.execute(delete(SearchChunk).where(SearchChunk.job_id == job_id))
                await session.commit()
                return "removed"
            wanted = snap.content_hash(embedder.name if embedder else NO_EMBEDDING)
            stored = (
                await session.execute(
                    select(SearchChunk.content_hash, SearchChunk.source_updated_at)
                    .where(SearchChunk.job_id == job_id)
                    .limit(1)
                )
            ).one_or_none()
            if stored is not None and stored[0] == wanted:
                if stored[1] != snap.updated_at:
                    # The job row was touched without its content changing. Record that the
                    # chunks are current so the repair pass stops finding this job.
                    await session.execute(
                        update(SearchChunk)
                        .where(SearchChunk.job_id == job_id, SearchChunk.content_hash == wanted)
                        .values(source_updated_at=snap.updated_at)
                    )
                    await session.commit()
                return "unchanged"
            assert snap.doc_type is not None and snap.data is not None
            doc = text.build(snap.doc_type, snap.data, snap.filename)
            vectors: list[list[float]] | None = None
            model: str | None = None
            if embedder is not None:
                vectors = await _reusable_vectors(session, job_id, doc, embedder.name)
                if vectors is not None:
                    model = embedder.name

        if embedder is not None and vectors is None:
            try:
                # No transaction is open while this (possibly remote) call runs.
                vectors = await embedder.embed([p.text for p in doc.passages], "document")
                model = embedder.name
            except EmbeddingError as exc:
                log.warning("search.embedding_failed", job_id=str(job_id), error=str(exc))
        stamp = snap.content_hash(model or NO_EMBEDDING)

        async with sessionmaker() as session:
            current = await _load(session, job_id, lock=True)
            if current is None:
                return "gone"
            if current != snap:
                continue  # the job changed while we were embedding: build from the new content
            await session.execute(delete(SearchChunk).where(SearchChunk.job_id == job_id))
            session.add_all(
                SearchChunk(
                    job_id=job_id,
                    api_key_id=snap.api_key_id,
                    visitor_id=snap.visitor_id,
                    ordinal=i,
                    doc_type=doc.facets.doc_type.value,
                    status=snap.status.value,
                    party=doc.facets.party,
                    identifier=doc.facets.identifier,
                    doc_date=doc.facets.doc_date,
                    amount=doc.facets.amount,
                    currency=doc.facets.currency,
                    text=passage.text,
                    keywords=passage.keywords,
                    title=doc.title,
                    embedding=vectors[i] if vectors else None,
                    embedding_model=model,
                    content_hash=stamp,
                    source_updated_at=current.updated_at,
                )
                for i, passage in enumerate(doc.passages)
            )
            await session.commit()
            return "indexed"
    return "conflict"


async def _reusable_vectors(
    session: AsyncSession, job_id: uuid.UUID, doc: text.IndexedDocument, model: str
) -> list[list[float]] | None:
    """The stored vectors, if the stored passages have exactly the text of the new ones.

    Approving a document in review changes its status but not a word of its text, so there
    is nothing to embed again.
    """
    rows = (
        await session.execute(
            select(SearchChunk.text, SearchChunk.embedding, SearchChunk.embedding_model)
            .where(SearchChunk.job_id == job_id)
            .order_by(SearchChunk.ordinal)
        )
    ).all()
    if len(rows) != len(doc.passages):
        return None
    vectors = []
    for row, passage in zip(rows, doc.passages, strict=True):
        if row[0] != passage.text or row[1] is None or row[2] != model:
            return None
        vectors.append(list(row[1]))
    return vectors


async def index_job_quietly(
    sessionmaker: async_sessionmaker[AsyncSession], job_id: uuid.UUID, embedder: Embedder | None
) -> None:
    """For callers whose own work is already committed: an index failure is logged, not raised."""
    try:
        outcome = await index_job(sessionmaker, job_id, embedder)
    except Exception:
        log.exception("search.index_failed", job_id=str(job_id))
        return
    if outcome == "conflict":
        log.warning("search.index_conflict", job_id=str(job_id))


class _Prefetched:
    """An embedder that answers from vectors computed earlier in one batch.

    Embedding one document per call wastes most of a local model's speed and, with a remote
    provider, one round trip per document. ``reindex`` embeds a batch of documents at once
    and hands this to ``index_job``, whose checks and locking stay as they are. A text that
    was not prefetched (the job changed in between) goes to the real embedder.
    """

    def __init__(self, inner: Embedder) -> None:
        self.name = inner.name
        self._inner = inner
        self._vectors: dict[str, list[float]] = {}

    async def prefetch(self, texts: Sequence[str]) -> None:
        self._vectors.clear()
        wanted = list(dict.fromkeys(texts))
        if wanted:
            vectors = await self._inner.embed(wanted, "document")
            self._vectors = dict(zip(wanted, vectors, strict=True))

    async def embed(self, texts: Sequence[str], kind: Kind) -> list[list[float]]:
        if kind == "document" and all(t in self._vectors for t in texts):
            return [self._vectors[t] for t in texts]
        return await self._inner.embed(texts, kind)


async def _prefetch(
    sessionmaker: async_sessionmaker[AsyncSession], ids: Sequence[uuid.UUID], embedder: _Prefetched
) -> None:
    """Embed, in one call, the passages of the jobs in ``ids`` that need new index entries."""
    texts: list[str] = []
    async with sessionmaker() as session:
        rows = await session.execute(
            select(SearchChunk.job_id, SearchChunk.content_hash).where(
                SearchChunk.job_id.in_(ids), SearchChunk.ordinal == 0
            )
        )
        stored = {row[0]: row[1] for row in rows}
        for job_id in ids:
            snap = await _load(session, job_id)
            if snap is None or snap.doc_type is None or snap.data is None or not snap.indexable:
                continue
            if stored.get(job_id) == snap.content_hash(embedder.name):
                continue
            texts.extend(
                p.text for p in text.build(snap.doc_type, snap.data, snap.filename).passages
            )
    try:
        await embedder.prefetch(texts)
    except EmbeddingError as exc:
        # index_job will ask again per document and store what it can without vectors.
        log.warning("search.embedding_failed", batch=len(texts), error=str(exc))


async def reindex(
    sessionmaker: async_sessionmaker[AsyncSession],
    embedder: Embedder | None,
    *,
    stale_only: bool = False,
    limit: int | None = None,
    batch: int = 200,
    api_key_ids: Sequence[uuid.UUID] | None = None,
) -> dict[str, int]:
    """Bring every job's chunks up to date and return a count per outcome.

    With ``stale_only`` (the repair pass) only jobs that need work are visited: searchable
    jobs with no chunks built from their current row by the current embedding provider, and
    jobs that are no longer searchable but still have chunks. Without it every job is read
    and compared, which is what a change of chunking or of embedding model needs.
    ``api_key_ids`` limits the pass to those tenants.
    """
    model = embedder.name if embedder else None
    current = exists().where(
        SearchChunk.job_id == Job.id,
        SearchChunk.source_updated_at == Job.updated_at,
        SearchChunk.embedding_model.is_not_distinct_from(model),
    )
    counts: dict[str, int] = {}
    last: uuid.UUID | None = None
    done = 0
    batched = _Prefetched(embedder) if embedder is not None else None
    while limit is None or done < limit:
        query = select(Job.id).order_by(Job.id).limit(batch)
        if api_key_ids is not None:
            query = query.where(Job.api_key_id.in_(api_key_ids))
        if last is not None:
            query = query.where(Job.id > last)
        if stale_only:
            # A finished job with nothing to index (no extracted data) is not stale: without
            # this it would be visited on every pass and could crowd out real work.
            indexable = (
                Job.status.in_(INDEXABLE)
                & Job.doc_type.in_([t.value for t in DocType])
                & (func.jsonb_typeof(Job.result["data"]) == "object")
            )
            query = query.where(
                (indexable & ~current) | (~indexable & exists().where(SearchChunk.job_id == Job.id))
            )
        else:
            # Everything that is or should be in the index.
            query = query.where(
                Job.status.in_(INDEXABLE) | exists().where(SearchChunk.job_id == Job.id)
            )
        async with sessionmaker() as session:
            ids = list((await session.scalars(query)).all())
        if not ids:
            break
        if limit is not None:
            ids = ids[: limit - done]
        if batched is not None:
            await _prefetch(sessionmaker, ids, batched)
        for job_id in ids:
            try:
                outcome: str = await index_job(sessionmaker, job_id, batched)
            except Exception:
                log.exception("search.index_failed", job_id=str(job_id))
                outcome = "error"
            counts[outcome] = counts.get(outcome, 0) + 1
            done += 1
        last = ids[-1]
    return counts
