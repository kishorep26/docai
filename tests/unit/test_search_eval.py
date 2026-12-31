"""The search eval's own parts: metrics and the generated corpus."""

from __future__ import annotations

import re

import pytest
from evals import search_metrics as m
from evals.search_corpus import build

from docai.schemas.documents import SCHEMAS, DocType
from docai.search import text

REL = {"a": 1, "b": 1, "c": 1}


def test_ndcg() -> None:
    assert m.ndcg(["a", "b", "c"], REL) == pytest.approx(1.0)
    assert m.ndcg(["x", "y"], REL) == 0.0
    assert m.ndcg([], REL) == 0.0
    assert m.ndcg(["a"], {}) == 0.0
    # One relevant result at rank 2 of an ideal three.
    ideal = 1 + 1 / 1.5849625007211563 + 0.5
    assert m.ndcg(["x", "a"], REL) == pytest.approx((1 / 1.5849625007211563) / ideal)
    assert m.ndcg(["a", "x", "b"], REL) > m.ndcg(["x", "a", "b"], REL)
    # Results past k do not count; graded gains prefer the better document first.
    assert m.ndcg(["x"] * 10 + ["a"], REL, k=10) == 0.0
    assert m.ndcg(["hi", "lo"], {"hi": 3, "lo": 1}) > m.ndcg(["lo", "hi"], {"hi": 3, "lo": 1})


def test_reciprocal_rank_recall_and_precision() -> None:
    assert m.reciprocal_rank(["x", "y", "a"], REL) == pytest.approx(1 / 3)
    assert m.reciprocal_rank(["x"], REL) == 0.0
    assert m.recall(["a", "x", "b"], REL) == pytest.approx(2 / 3)
    # With more relevant documents than fit in the top k, finding k of them is full recall.
    many = {str(i): 1 for i in range(50)}
    assert m.recall([str(i) for i in range(10)], many, k=10) == 1.0
    assert m.precision(["a", "x"], REL) == 0.5
    assert m.precision([], REL) == 1.0


def test_percentile() -> None:
    values = [5.0, 1.0, 3.0, 2.0, 4.0]
    assert (m.percentile(values, 0.5), m.percentile(values, 0.95), m.percentile([], 0.5)) == (
        3.0,
        5.0,
        0.0,
    )


@pytest.fixture(scope="module")
def corpus():  # type: ignore[no-untyped-def]
    return build(seed=11, documents=600)


def test_corpus_is_reproducible_and_valid(corpus) -> None:  # type: ignore[no-untyped-def]
    again = build(seed=11, documents=600)
    assert [d.data for d in again.docs] == [d.data for d in corpus.docs]
    assert [(q.text, q.relevant) for q in again.queries] == [
        (q.text, q.relevant) for q in corpus.queries
    ]
    assert build(seed=12, documents=600).docs[0].data != corpus.docs[0].data
    for doc in corpus.docs:  # the same shapes the pipeline stores
        SCHEMAS[DocType(doc.doc_type)].model_validate(doc.data)
    assert {d.doc_type for d in corpus.docs} == {t.value for t in DocType}


def test_every_query_has_answers_that_exist(corpus) -> None:  # type: ignore[no-untyped-def]
    keys = {d.key for d in corpus.docs}
    categories = {q.category for q in corpus.queries}
    assert categories == {
        "known_item",
        "entity",
        "structured",
        "item",
        "question",
        "typo",
        "concept",
    }
    for query in corpus.queries:
        assert query.relevant and set(query.relevant) <= keys, query.text
    assert len({q.id for q in corpus.queries}) == len(corpus.queries)


def test_concept_queries_share_no_word_with_their_answers(corpus) -> None:  # type: ignore[no-untyped-def]
    """Otherwise the category would not measure what word matching cannot do."""
    by_key = {d.key: d for d in corpus.docs}
    ignored = {"and", "the", "for", "our", "from", "that", "while", "receipts", "invoices"}
    for query in (q for q in corpus.queries if q.category == "concept"):
        words = {w for w in re.findall(r"[a-z]+", query.text.lower()) if len(w) > 2} - ignored
        for key in query.relevant:
            doc = by_key[key]
            passages = text.build(DocType(doc.doc_type), doc.data, doc.filename).passages
            body = " ".join(p.text for p in passages).lower()
            # A shared five-letter prefix is stricter than sharing a stem.
            shared = {w for w in words if re.search(rf"\b{w[:5]}", body)}
            assert not shared, (query.text, shared, doc.party)


def test_typo_queries_really_are_misspelled(corpus) -> None:  # type: ignore[no-untyped-def]
    names = {word.lower() for vendor in corpus.vendors for word in vendor.split()}
    for query in (q for q in corpus.queries if q.category == "typo"):
        assert query.text.split()[0].lower() not in names, query.text
