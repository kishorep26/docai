"""Embedding providers for semantic search.

Search works without one (lexical only). With one, documents are embedded when they are
indexed and queries when they are searched; the two must use the same provider.

* ``hash``: character n-grams hashed into a fixed-size vector. No model and no network, so
  it is deterministic and instant. It matches spelling variants ("Northwnd"), not meaning.
  It exists for tests and as a fallback, and the retrieval eval reports it as its own row.
* ``fastembed``: a small sentence-embedding model run locally with ONNX (optional extra
  ``docai[embeddings]``). Free, no data leaves the machine.
* ``openai_compat``: any OpenAI-compatible ``/embeddings`` endpoint.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from functools import lru_cache
from typing import Any, Literal, Protocol

import anyio
import httpx

from docai.core.config import Settings
from docai.db.models import EMBEDDING_DIM

Kind = Literal["document", "query"]


class EmbeddingError(RuntimeError):
    pass


class Embedder(Protocol):
    name: str

    async def embed(self, texts: Sequence[str], kind: Kind) -> list[list[float]]:
        """One unit-length vector of ``EMBEDDING_DIM`` floats per text."""
        ...


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    return [v / norm for v in vector] if norm else vector


class HashEmbedder:
    """Feature hashing of word and character n-grams (the "hashing trick")."""

    name = "hash-ngram-v1"

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        self.dim = dim

    def embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        counts: dict[str, int] = {}
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            counts[word] = counts.get(word, 0) + 1
            padded = f"^{word}$"
            for n in (3, 4):
                for i in range(len(padded) - n + 1):
                    gram = "#" + padded[i : i + n]
                    counts[gram] = counts.get(gram, 0) + 1
        for feature, count in counts.items():
            digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            # Whole words weigh more than their fragments; repeats count sub-linearly.
            weight = (1.0 if feature[0] != "#" else 0.35) * (1.0 + math.log(count))
            vector[index] += sign * weight
        return _normalize(vector)

    async def embed(self, texts: Sequence[str], kind: Kind) -> list[list[float]]:
        return [self.embed_one(t) for t in texts]


class FastEmbedEmbedder:
    """A local ONNX sentence-embedding model via the ``fastembed`` package."""

    def __init__(self, model: str) -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # pragma: no cover - depends on the optional extra
            raise EmbeddingError(
                "DOCAI_EMBEDDING_PROVIDER=fastembed needs the optional dependency: "
                'pip install "docai[embeddings]"'
            ) from exc
        self.name = model
        self._model: Any = TextEmbedding(model_name=model)

    def _run(self, texts: Sequence[str], kind: Kind) -> list[list[float]]:
        # The model family uses a different instruction for queries than for passages.
        run = self._model.query_embed if kind == "query" else self._model.passage_embed
        return [_normalize([float(x) for x in vector]) for vector in run(list(texts))]

    async def embed(self, texts: Sequence[str], kind: Kind) -> list[list[float]]:
        vectors = await anyio.to_thread.run_sync(self._run, texts, kind)
        _check(vectors, len(texts))
        return vectors


class OpenAICompatEmbedder:
    """``POST {base_url}/embeddings`` in the OpenAI format."""

    def __init__(
        self,
        base_url: str,
        api_key: str | None,
        model: str,
        *,
        timeout_s: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.name = model
        self._model = model
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
            timeout=timeout_s,
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def embed(self, texts: Sequence[str], kind: Kind) -> list[list[float]]:
        if not texts:
            return []
        try:
            response = await self._client.post(
                "/embeddings",
                json={"model": self._model, "input": list(texts), "dimensions": EMBEDDING_DIM},
            )
            response.raise_for_status()
            rows = sorted(response.json()["data"], key=lambda row: row["index"])
            vectors = [_normalize([float(x) for x in row["embedding"]]) for row in rows]
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            # The provider's message may quote the input; keep it out of API responses.
            raise EmbeddingError(f"embedding request failed: {type(exc).__name__}") from exc
        _check(vectors, len(texts))
        return vectors


def _check(vectors: list[list[float]], expected: int) -> None:
    if len(vectors) != expected:
        raise EmbeddingError(f"got {len(vectors)} embeddings for {expected} texts")
    for vector in vectors:
        if len(vector) != EMBEDDING_DIM:
            raise EmbeddingError(
                f"the embedding model returns {len(vector)} dimensions; the index stores "
                f"{EMBEDDING_DIM}. Use a {EMBEDDING_DIM}-dimension model."
            )


@lru_cache(maxsize=4)
def _cached(
    provider: str, model: str, base_url: str, api_key: str | None, timeout_s: float
) -> Embedder | None:
    if provider == "hash":
        return HashEmbedder()
    if provider == "fastembed":
        return FastEmbedEmbedder(model)
    if provider == "openai_compat":
        return OpenAICompatEmbedder(base_url, api_key, model, timeout_s=timeout_s)
    return None


def build_embedder(settings: Settings) -> Embedder | None:
    """The configured embedder, or None when semantic search is off. One per process."""
    return _cached(
        settings.embedding_provider,
        settings.embedding_model,
        settings.embedding_base_url,
        settings.embedding_api_key,
        settings.embedding_timeout_s,
    )
