"""Embedding providers: the hash fallback and the OpenAI-compatible client."""

from __future__ import annotations

import json
import math
from collections.abc import Callable

import httpx
import pytest

from docai.core.config import Settings
from docai.db.models import EMBEDDING_DIM
from docai.search.embeddings import (
    EmbeddingError,
    HashEmbedder,
    OpenAICompatEmbedder,
    build_embedder,
)


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


async def test_hash_vectors_are_unit_length_and_repeatable() -> None:
    embedder = HashEmbedder()
    [a, b] = await embedder.embed(
        ["Northwind Traders invoice", "Northwind Traders invoice"], "document"
    )
    assert a == b
    assert len(a) == EMBEDDING_DIM
    assert math.sqrt(sum(x * x for x in a)) == pytest.approx(1.0)
    assert (await embedder.embed([""], "query"))[0] == [0.0] * EMBEDDING_DIM  # no NaN


async def test_hash_matches_spelling_not_meaning() -> None:
    embedder = HashEmbedder()
    doc, typo, synonym, other = await embedder.embed(
        ["espresso croissant", "espreso croisant", "coffee pastry", "quarterly tax filing"],
        "document",
    )
    assert cosine(doc, typo) > 0.4
    # It has no idea that coffee is espresso: unrelated words are unrelated vectors.
    assert abs(cosine(doc, synonym)) < 0.1
    assert abs(cosine(doc, other)) < 0.1


def _client(handler: Callable[[httpx.Request], httpx.Response]) -> OpenAICompatEmbedder:
    return OpenAICompatEmbedder(
        "https://embed.test/v1/", "sk-test", "tiny-embed", transport=httpx.MockTransport(handler)
    )


async def test_openai_compatible_request_and_response() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        texts = json.loads(request.content)["input"]
        # Out of order on purpose: the client must sort by index.
        data = [
            {"index": i, "embedding": [float(i + 1)] * EMBEDDING_DIM} for i in range(len(texts))
        ]
        return httpx.Response(200, json={"data": list(reversed(data))})

    embedder = _client(handler)
    try:
        vectors = await embedder.embed(["a", "b"], "document")
        assert await embedder.embed([], "query") == []
    finally:
        await embedder.aclose()
    [request] = seen
    assert str(request.url) == "https://embed.test/v1/embeddings"
    assert request.headers["Authorization"] == "Bearer sk-test"
    assert json.loads(request.content) == {
        "model": "tiny-embed",
        "input": ["a", "b"],
        "dimensions": EMBEDDING_DIM,
    }
    assert len(vectors) == 2
    for vector in vectors:  # normalised whatever the provider returns
        assert math.sqrt(sum(x * x for x in vector)) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500, json={"error": {"message": "the input was: SECRET TEXT"}}),
        httpx.Response(200, json={"nope": []}),
        httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 2.0]}]}),
        httpx.Response(200, json={"data": []}),
        httpx.Response(200, text="not json"),
    ],
)
async def test_provider_failures_become_embedding_errors(response: httpx.Response) -> None:
    embedder = _client(lambda request: response)
    try:
        with pytest.raises(EmbeddingError) as err:
            await embedder.embed(["SECRET TEXT"], "document")
    finally:
        await embedder.aclose()
    assert "SECRET" not in str(err.value)


async def test_network_errors_become_embedding_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom", request=request)

    embedder = _client(handler)
    try:
        with pytest.raises(EmbeddingError):
            await embedder.embed(["x"], "query")
    finally:
        await embedder.aclose()


def test_build_embedder() -> None:
    assert build_embedder(Settings(embedding_provider="none")) is None
    hashed = build_embedder(Settings(embedding_provider="hash"))
    assert isinstance(hashed, HashEmbedder)
    assert build_embedder(Settings(embedding_provider="hash")) is hashed  # one per process
