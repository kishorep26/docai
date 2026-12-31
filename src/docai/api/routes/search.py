"""Search over processed documents."""

from __future__ import annotations

import dataclasses
from datetime import date
from decimal import Decimal
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, Request, status

from docai.api.deps import ApiKeyDep, SessionDep, SettingsDep, VisitorDep
from docai.schemas.api import SearchHit, SearchInterpretation, SearchOut
from docai.schemas.documents import DocType
from docai.search import retrieve
from docai.search.embeddings import Embedder, EmbeddingError
from docai.search.query import parse

router = APIRouter(prefix="/v1", tags=["search"])


@router.get(
    "/search",
    response_model=SearchOut,
    summary="Search processed documents",
    description=(
        "Finds documents by what was extracted from them. The query is plain language: "
        "words are matched against the extracted text (and, when an embedding provider is "
        "configured, by meaning), while a document type, an amount, a date range or a "
        "currency in the query becomes a filter. `invoices from Northwind over $500 in "
        'March 2026` searches invoices of that month above that total for "Northwind". '
        "The response says how the query was read. Explicit filter parameters override "
        "what was read from the query.\n\n"
        "Only documents that finished processing are searchable (`completed` and "
        "`needs_review`). ID numbers, dates of birth and addresses on ID cards are not "
        "searchable: they are not copied into the index."
    ),
)
async def search_documents(
    request: Request,
    api_key: ApiKeyDep,
    session: SessionDep,
    settings: SettingsDep,
    visitor: VisitorDep,
    q: Annotated[str, Query(min_length=1, max_length=500, description="The search query")],
    mode: Annotated[
        Literal["auto", "lexical", "semantic", "hybrid"],
        Query(description="auto = hybrid when an embedding provider is configured"),
    ] = "auto",
    limit: Annotated[int, Query(ge=1, le=200)] = 10,
    interpret: Annotated[
        bool, Query(description="Read filters out of the query text (false: match every word)")
    ] = True,
    doc_type: Annotated[list[DocType] | None, Query()] = None,
    date_from: Annotated[date | None, Query()] = None,
    date_to: Annotated[date | None, Query()] = None,
    amount_min: Annotated[Decimal | None, Query(ge=0)] = None,
    amount_max: Annotated[Decimal | None, Query(ge=0)] = None,
    currency: Annotated[str | None, Query(pattern=r"^[A-Za-z]{3}$")] = None,
) -> SearchOut:
    scope = retrieve.Scope(api_key.id)
    if api_key.kind == "demo":
        # All visitors of the public demo share one key; each sees only their own uploads.
        if not visitor:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "X-DocAI-Visitor is required")
        scope = retrieve.Scope(api_key.id, visitor)

    embedder: Embedder | None = request.app.state.embedder
    if mode in ("semantic", "hybrid") and embedder is None:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            f"mode={mode} needs an embedding provider; this deployment has none "
            "(lexical search only)",
        )

    query = parse(q, interpret=interpret)
    # Explicit parameters win over what was read from the query text.
    query = dataclasses.replace(
        query,
        doc_types=tuple(doc_type) if doc_type else query.doc_types,
        date_from=date_from or query.date_from,
        date_to=date_to or query.date_to,
        amount_min=amount_min if amount_min is not None else query.amount_min,
        amount_max=amount_max if amount_max is not None else query.amount_max,
        currency=currency.upper() if currency else query.currency,
    )

    try:
        result = await retrieve.search(
            session,
            scope,
            query,
            embedder=embedder,
            mode=mode,
            limit=min(limit, settings.search_max_limit),
            candidates=max(settings.search_candidates, limit),
            min_similarity=settings.search_min_similarity,
            exact_scan_max_chunks=settings.search_exact_scan_max_chunks,
        )
    except EmbeddingError as exc:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, f"embedding provider unavailable: {exc}"
        ) from exc
    return SearchOut(
        query=query.raw,
        interpreted=SearchInterpretation(**query.describe(), corrections=result.corrections),
        mode=result.mode,
        embedding=embedder.name if embedder and "semantic" in result.retrievers else None,
        degraded=result.degraded,
        took_ms=result.took_ms,
        hits=[
            SearchHit(
                job_id=hit.job_id,
                document_id=hit.document_id,
                filename=hit.filename,
                doc_type=hit.doc_type,
                status=hit.status,
                score=round(hit.score, 6),
                matched=hit.ranks,
                similarity=hit.similarity,
                snippet=hit.snippet,
                party=hit.party,
                doc_date=hit.doc_date,
                amount=float(hit.amount) if hit.amount is not None else None,
                currency=hit.currency,
            )
            for hit in result.hits
            if hit.document_id is not None  # deleted between ranking and loading
        ],
    )
