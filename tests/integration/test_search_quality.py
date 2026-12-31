"""A floor under search quality.

The full eval (``python -m evals.search_eval``) compares every retriever on 3,000 documents
and needs an embedding model. This runs the part that needs no model on a smaller corpus on
every CI run, so a change that makes ranking worse fails a test instead of going unnoticed.
The floors sit a little under the measured values (in the comments): they catch a
regression, not noise.
"""

from __future__ import annotations

import pytest
from evals.search_corpus import build
from evals.search_eval import load_corpus, postgres_default, reading_accuracy, score, system
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from docai.db.models import ApiKey
from docai.search.embeddings import HashEmbedder
from docai.search.index import reindex

Sessions = async_sessionmaker[AsyncSession]


@pytest.fixture(scope="module")
def corpus():  # type: ignore[no-untyped-def]
    return build(seed=11, documents=600)


async def test_search_quality_does_not_regress(
    sessionmaker: Sessions, api_key: ApiKey, corpus
) -> None:  # type: ignore[no-untyped-def]
    ids = await load_corpus(sessionmaker, api_key.id, corpus.docs)
    counts = await reindex(sessionmaker, HashEmbedder(), api_key_ids=[api_key.id])
    assert counts == {"indexed": len(corpus.docs)}

    async def ndcg(ranker) -> dict[str, float]:  # type: ignore[no-untyped-def]
        scored = await score(sessionmaker, corpus, ids, ranker)
        return {name: values["ndcg"] for name, values in scored["categories"].items()}

    tenant = api_key.id
    full = await ndcg(system(tenant, "lexical", None, interpret=True))
    floors = {
        "known_item": 0.97,  # measured 1.00
        "entity": 0.95,  # 1.00
        "structured": 0.95,  # 1.00
        "item": 0.95,  # 1.00
        "question": 0.95,  # 1.00
        "typo": 0.90,  # 0.99
    }
    assert {k: v for k, v in full.items() if k in floors and v < floors[k]} == {}
    # Word matching cannot answer these by construction; a non-zero score would mean the
    # corpus leaks query words into the documents.
    assert full["concept"] < 0.05

    # Each part earns its place: take it away and the category it exists for drops.
    plain = await ndcg(system(tenant, "lexical", None, interpret=False, spelling=False))
    assert plain["typo"] < full["typo"] - 0.4  # measured 0.34 against 0.99
    assert plain["structured"] < full["structured"] - 0.2  # 0.74 against 1.00
    baseline = await ndcg(postgres_default(tenant))
    assert baseline["question"] < 0.1 < 0.9 < full["question"]  # AND finds nothing in sentences

    # Hashed n-gram vectors alone are a weak retriever, but not a broken one.
    vectors = HashEmbedder()
    hashed = await ndcg(system(tenant, "semantic", vectors, interpret=False))
    assert hashed["item"] > 0.85  # 0.97
    assert hashed["known_item"] < full["known_item"]  # 0.60 against 1.00

    # Adding a second retriever must not cost the exact lookups: a document containing
    # every word asked for stays ahead of one that two weak signals agree on.
    exact = ("known_item", "entity", "structured", "item")
    hybrid = await ndcg(system(tenant, "hybrid", vectors, interpret=True))
    assert {k: hybrid[k] for k in exact if hybrid[k] < 0.99} == {}  # all 1.00
    fused = await ndcg(system(tenant, "hybrid", vectors, interpret=True, complete_first=False))
    assert all(fused[k] <= hybrid[k] for k in exact)
    assert sum(fused[k] for k in exact) < sum(hybrid[k] for k in exact)  # 3.97 against 4.00
    # Above the exact-scan limit the planner may use the vector index, which is approximate:
    # the scores stay close to the exact scan's, not equal to them.
    indexed = await ndcg(system(tenant, "hybrid", vectors, interpret=True, exact_scan_max_chunks=0))
    assert all(abs(indexed[k] - hybrid[k]) < 0.05 for k in hybrid)


async def test_structured_queries_are_read_as_intended(corpus) -> None:  # type: ignore[no-untyped-def]
    report = await reading_accuracy(corpus)
    assert report["wrong"] == []
    assert report["correct"] == report["queries"] > 50
