"""Search over processed documents: indexing, ranking, scoping and repair, on real Postgres."""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from typing import Any

import httpx
import pytest
from sqlalchemy import delete, func, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from docai.api.app import create_app
from docai.cli import ensure_key
from docai.core.config import Settings
from docai.db.models import ApiKey, Document, Job, JobStatus, SearchChunk
from docai.llm.base import LLMProvider
from docai.search.embeddings import Embedder, EmbeddingError, HashEmbedder, Kind
from docai.search.index import index_job, reindex
from docai.storage import LocalStorage
from docai.worker.runner import Worker
from tests.integration.conftest import API_KEY, submit

Sessions = async_sessionmaker[AsyncSession]
OTHER_KEY = "dai_otherkey_" + "y" * 32
DEMO_KEY = "dai_demokey1_" + "d" * 32


class Recording(HashEmbedder):
    """The hash embedder, counting calls and failing or interfering on request."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[Kind, int]] = []
        self.fail: set[Kind] = set()
        self.before: Callable[[], Awaitable[None]] | None = None

    async def embed(self, texts: Sequence[str], kind: Kind) -> list[list[float]]:
        self.calls.append((kind, len(texts)))
        if self.before is not None:
            hook, self.before = self.before, None
            await hook()
        if kind in self.fail:
            raise EmbeddingError("provider down")
        return await super().embed(texts, kind)

    def count(self, kind: Kind) -> int:
        return sum(1 for k, _ in self.calls if k == kind)


@pytest.fixture
def embedder() -> Recording:
    return Recording()


@pytest.fixture
async def client(
    settings: Settings, sessionmaker: Sessions, provider: LLMProvider, embedder: Recording
) -> AsyncIterator[httpx.AsyncClient]:
    settings = settings.model_copy(update={"demo_api_key": DEMO_KEY})
    app = create_app(
        settings,
        storage=LocalStorage(settings.storage_local_dir),
        provider=provider,
        embedder=embedder,
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
            headers={"Authorization": f"Bearer {API_KEY}"},
        ) as c,
    ):
        yield c


@pytest.fixture
def indexing_worker(
    settings: Settings, sessionmaker: Sessions, provider: LLMProvider, embedder: Recording
) -> Worker:
    storage = LocalStorage(settings.storage_local_dir)
    return Worker(settings, sessionmaker, storage, provider, embedder)


def invoice(
    number: str, vendor: str, total: float, day: str, *items: str, **extra: Any
) -> dict[str, Any]:
    return {
        "invoice_number": number,
        "invoice_date": day,
        "vendor_name": vendor,
        "customer_name": "Acme Robotics LLC",
        "currency": "USD",
        "line_items": [{"description": d, "quantity": 1, "amount": 10.0} for d in items],
        "total": total,
        **extra,
    }


def receipt(
    merchant: str, total: float, day: str, *items: str, currency: str = "USD"
) -> dict[str, Any]:
    return {
        "merchant_name": merchant,
        "transaction_date": day,
        "currency": currency,
        "line_items": [{"description": d, "quantity": 1, "amount": 4.0} for d in items],
        "total": total,
    }


async def seed(
    sessions: Sessions,
    key: ApiKey,
    doc_type: str,
    data: dict[str, Any] | None,
    *,
    embedder: Embedder | None,
    filename: str = "scan.pdf",
    status: JobStatus = JobStatus.completed,
    visitor: str | None = None,
    index: bool = True,
) -> uuid.UUID:
    """A finished job as the pipeline would have left it, and (by default) its index entries."""
    async with sessions() as session:
        document = Document(
            api_key_id=key.id,
            filename=filename,
            content_type="application/pdf",
            size_bytes=1,
            sha256=hashlib.sha256(uuid.uuid4().bytes).hexdigest(),
            storage_key=f"test/{uuid.uuid4()}",
        )
        job = Job(
            api_key_id=key.id,
            document=document,
            status=status,
            doc_type=doc_type,
            result={"doc_type": doc_type, "data": data} if data is not None else None,
            visitor_id=visitor,
            reviews=[],
        )
        session.add_all([document, job])
        await session.commit()
        job_id = job.id
    if index:
        assert await index_job(sessions, job_id, embedder) in ("indexed", "removed")
    return job_id


async def find(client: httpx.AsyncClient, q: str, **params: Any) -> dict[str, Any]:
    r = await client.get("/v1/search", params={"q": q, **params})
    assert r.status_code == 200, r.text
    body: dict[str, Any] = r.json()
    return body


def ids(body: dict[str, Any]) -> list[str]:
    return [hit["job_id"] for hit in body["hits"]]


async def chunks(sessions: Sessions, job_id: uuid.UUID) -> list[SearchChunk]:
    async with sessions() as session:
        rows = await session.scalars(
            select(SearchChunk).where(SearchChunk.job_id == job_id).order_by(SearchChunk.ordinal)
        )
        return list(rows)


# -- the whole path ----------------------------------------------------------------------------


async def test_a_processed_upload_is_searchable(
    client: httpx.AsyncClient, api_key: ApiKey, indexing_worker: Worker, dataset: dict[str, Any]
) -> None:
    sample = dataset["invoice_01"]  # INV-2144, Orbital Parts Co, 591.96 USD, 2026-03-28
    job = (await submit(client, sample.render(), sample.filename)).json()
    assert ids(await find(client, "Orbital Parts")) == []  # queued: nothing to find yet
    assert await indexing_worker.run_once()

    body = await find(client, "inv 2144 from Orbital Parts")
    assert body["mode"] == "hybrid"
    assert body["embedding"] == "hash-ngram-v1"
    assert body["degraded"] is None
    assert body["interpreted"]["text"] == "inv 2144 Orbital Parts"
    [hit] = body["hits"]
    assert hit["job_id"] == job["id"]
    assert hit["document_id"] == job["document"]["id"]
    assert hit["filename"] == sample.filename
    assert (hit["doc_type"], hit["status"]) == ("invoice", "completed")
    assert (hit["party"], hit["doc_date"]) == ("Orbital Parts Co", "2026-03-28")
    assert (hit["amount"], hit["currency"]) == (591.96, "USD")
    assert hit["matched"] == {"lexical": 1, "semantic": 1}
    assert "**Orbital**" in hit["snippet"]

    # The number in any spelling, through the exact identifier match as well.
    for spelling in ("INV-2144", "inv2144", "Inv 2144", "invoice #2144"):
        assert ids(await find(client, spelling)) == [job["id"]], spelling
    assert (await find(client, "INV-2144"))["hits"][0]["matched"]["identifier"] == 1

    # A filter read from the query that the document fails.
    assert ids(await find(client, "Orbital Parts over $600")) == []
    assert ids(await find(client, "Orbital Parts receipts")) == []
    assert ids(await find(client, "Orbital Parts in March 2026")) == [job["id"]]


# -- ranking -----------------------------------------------------------------------------------


@pytest.fixture
async def library(sessionmaker: Sessions, api_key: ApiKey, embedder: Recording) -> dict[str, str]:
    """A small set of documents with known contents."""

    async def add(doc_type: str, data: dict[str, Any], **kw: Any) -> str:
        return str(await seed(sessionmaker, api_key, doc_type, data, embedder=embedder, **kw))

    return {
        "nw_dock": await add(
            "invoice",
            invoice(
                "INV-2041",
                "Northwind Traders",
                1284.50,
                "2026-03-14",
                "USB-C dock",
                "Gyroscope module",
            ),
        ),
        "nw_paper": await add(
            "invoice",
            invoice("INV-2042", "Northwind Traders", 310.00, "2026-03-20", "Printer paper"),
        ),
        "nw_ink": await add(
            "invoice",
            invoice("INV-2043", "Northwind Traders", 88.00, "2026-04-02", "Ink cartridges"),
        ),
        "orbital": await add(
            "invoice", invoice("INV-7001", "Orbital Parts Co", 940.00, "2026-03-09", "Bearing kit")
        ),
        "cafe": await add(
            "receipt", receipt("Bean There Cafe", 12.40, "2026-03-11", "Espresso", "Croissant")
        ),
        "cafe_eur": await add(
            "receipt", receipt("Cafe Lumiere", 18.00, "2026-05-02", "Espresso", currency="EUR")
        ),
        "passport": await add(
            "id_card",
            {
                "id_type": "passport",
                "id_number": "P1234567",
                "full_name": "Asha Verma",
                "date_of_birth": "1991-06-02",
                "issuing_authority": "Department of State",
                "expiry_date": "2031-01-01",
            },
        ),
    }


async def test_a_rare_word_outranks_a_common_one(
    client: httpx.AsyncClient, library: dict[str, str]
) -> None:
    # "Northwind" is on three invoices, "gyroscope" on one of them.
    body = await find(client, "Northwind gyroscope", mode="lexical")
    assert ids(body)[0] == library["nw_dock"]
    assert set(ids(body)) == {library["nw_dock"], library["nw_paper"], library["nw_ink"]}
    assert "**Gyroscope**" in body["hits"][0]["snippet"]


async def test_term_weights_come_from_the_callers_own_documents(
    client: httpx.AsyncClient, sessionmaker: Sessions, api_key: ApiKey
) -> None:
    """Without rarity weights the shorter documents would win: ``ts_rank`` only knows length."""
    for i in range(6):
        await seed(
            sessionmaker,
            api_key,
            "generic_form",
            {"form_title": f"Checklist {i}", "fields": [{"key": "Grade", "value": "alpha"}]},
            embedder=None,
        )
    rare = await seed(
        sessionmaker,
        api_key,
        "generic_form",
        {
            "form_title": "Site inspection",
            "fields": [{"key": f"Item {i}", "value": "passed without remarks"} for i in range(8)]
            + [{"key": "Coolant", "value": "zeta grade"}],
        },
        embedder=None,
    )
    body = await find(client, "alpha zeta", mode="lexical")
    assert len(body["hits"]) == 7
    assert body["hits"][0]["job_id"] == str(rare)


async def test_a_word_in_a_documents_name_counts_for_more_than_one_in_its_body(
    client: httpx.AsyncClient, sessionmaker: Sessions, api_key: ApiKey
) -> None:
    # Both contain "cedar" and "group": one as its vendor, one in an address and a customer.
    street = await seed(
        sessionmaker,
        api_key,
        "invoice",
        invoice(
            "INV-1",
            "Orbital Parts Co",
            10.0,
            "2026-03-14",
            "Cedar planks",
            vendor_address="12 Cedar Street",
            customer_name="Pinnacle Dental Group",
        ),
        embedder=None,
    )
    vendor = await seed(
        sessionmaker,
        api_key,
        "invoice",
        invoice("INV-2", "Cedar Group", 10.0, "2026-03-14", "Bearing kit", "Gear assembly", "Pump"),
        embedder=None,
    )
    assert ids(await find(client, "Cedar Group", mode="lexical")) == [str(vendor), str(street)]


async def test_a_document_with_every_query_word_comes_before_a_stronger_partial_match(
    client: httpx.AsyncClient, sessionmaker: Sessions, api_key: ApiKey, embedder: Recording
) -> None:
    # "Walnut" is one document's vendor, which counts ten times a word in the body, and
    # that document has no "shelving". The other has both words, in its line items.
    named = await seed(
        sessionmaker,
        api_key,
        "invoice",
        invoice("INV-1", "Walnut Works", 10.0, "2026-03-14", "Bearing kit"),
        embedder=embedder,
    )
    both = await seed(
        sessionmaker,
        api_key,
        "invoice",
        invoice("INV-2", "Orbital Parts Co", 10.0, "2026-03-14", "Walnut shelving", "Pump"),
        embedder=embedder,
    )
    for i in range(3):  # so that neither word is in every document
        await seed(
            sessionmaker,
            api_key,
            "invoice",
            invoice(f"INV-9{i}", "Cedar Group", 10.0, "2026-03-14", "Gear assembly"),
            embedder=embedder,
        )
    for mode in ("lexical", "hybrid"):
        assert ids(await find(client, "walnut shelving", mode=mode))[:2] == [str(both), str(named)]
    # A word found in none of the caller's documents is not required ("zzyzx" here), but a
    # query that is mostly such words has no complete matches: the usual order applies.
    assert ids(await find(client, "walnut shelving zzyzx", mode="lexical"))[0] == str(both)
    assert ids(await find(client, "walnut zzyzx", mode="lexical")) == [str(named), str(both)]


async def test_a_misspelled_name_is_corrected_from_the_callers_documents(
    client: httpx.AsyncClient, sessionmaker: Sessions, library: dict[str, str]
) -> None:
    northwind = {library["nw_dock"], library["nw_paper"], library["nw_ink"]}
    for wrong in ("Nortwind", "Northwidn", "northwnd"):  # dropped, swapped, dropped
        body = await find(client, f"{wrong} invoices", mode="lexical")
        assert body["interpreted"]["corrections"] == {wrong.lower(): "northwind"}, wrong
        assert set(ids(body)) == northwind, wrong
        assert "**Northwind**" in body["hits"][0]["snippet"]
    # Known words, short words and words that are not close to any name are left alone.
    for q in ("Northwind", "Orbitals", "xyzzy invoices", "dock", "esp"):
        assert (await find(client, q, mode="lexical"))["interpreted"]["corrections"] == {}, q
    # A correction never reaches into another tenant's names.
    async with sessionmaker() as session:
        other = await ensure_key(session, OTHER_KEY, "other")
    await seed(
        sessionmaker,
        other,
        "invoice",
        invoice("INV-9", "Halvorsen Marine", 10.0, "2026-03-14", "Rope"),
        embedder=None,
    )
    body = await find(client, "Halvorsn invoices", mode="lexical")
    assert body["interpreted"]["corrections"] == {}
    r = await client.get(
        "/v1/search",
        params={"q": "Halvorsn", "mode": "lexical"},
        headers={"Authorization": f"Bearer {OTHER_KEY}"},
    )
    assert r.json()["interpreted"]["corrections"] == {"halvorsn": "halvorsen"}
    assert len(r.json()["hits"]) == 1


async def test_a_word_that_matches_nothing_does_not_empty_the_results(
    client: httpx.AsyncClient, library: dict[str, str]
) -> None:
    body = await find(client, "warranty terms for the Northwind gyroscope", mode="lexical")
    assert ids(body)[0] == library["nw_dock"]


async def test_filters_alone_list_matching_documents_newest_first(
    client: httpx.AsyncClient, library: dict[str, str]
) -> None:
    body = await find(client, "invoices over $300 in March 2026")
    assert body["mode"] == "filter"
    assert body["interpreted"] == {
        "text": "",
        "doc_types": ["invoice"],
        "amount_min": 300.01,
        "amount_max": None,
        "date_from": "2026-03-01",
        "date_to": "2026-03-31",
        "currency": None,
        "corrections": {},
    }
    assert ids(body) == [library["nw_paper"], library["nw_dock"], library["orbital"]]
    assert body["hits"][0]["matched"] == {"filter": 1}
    assert ids(await find(client, "EUR receipts")) == [library["cafe_eur"]]


async def test_explicit_parameters_override_the_reading_of_the_query(
    client: httpx.AsyncClient, library: dict[str, str]
) -> None:
    async def lexical(q: str, **params: Any) -> list[str]:
        return ids(await find(client, q, mode="lexical", **params))

    both = {library["cafe_eur"], library["cafe"]}
    assert set(await lexical("espresso")) == both
    assert await lexical("espresso", currency="eur") == [library["cafe_eur"]]
    assert await lexical("espresso", date_to="2026-03-31") == [library["cafe"]]
    assert await lexical("espresso", date_from="2026-04-01") == [library["cafe_eur"]]
    assert await lexical("espresso", amount_min="15") == [library["cafe_eur"]]
    assert await lexical("espresso", amount_max="15") == [library["cafe"]]
    assert await lexical("espresso", doc_type="invoice") == []
    body = await find(client, "espresso receipts", doc_type=["invoice", "id_card"])
    assert body["interpreted"]["doc_types"] == ["invoice", "id_card"]
    # Without interpretation "receipts" is a word like any other.
    body = await find(client, "espresso receipts over $15", interpret="false", mode="lexical")
    assert body["interpreted"]["doc_types"] == []
    assert set(ids(body)) == both


async def test_hybrid_puts_documents_both_retrievers_agree_on_first(
    client: httpx.AsyncClient, library: dict[str, str]
) -> None:
    body = await find(client, "Northwind gyroscope")
    assert body["mode"] == "hybrid"
    first = body["hits"][0]
    assert first["job_id"] == library["nw_dock"]
    assert first["matched"] == {"lexical": 1, "semantic": 1}
    # Nearest neighbours always exist, so documents with no matching word follow, marked
    # as semantic-only and with their similarity, for the caller to cut where it likes.
    tail = [h for h in body["hits"] if "lexical" not in h["matched"]]
    assert tail and all(h["similarity"] < first["similarity"] for h in tail)
    assert [h["score"] for h in body["hits"]] == sorted(
        (h["score"] for h in body["hits"]), reverse=True
    )


async def test_semantic_mode_finds_what_the_words_alone_miss(
    client: httpx.AsyncClient, library: dict[str, str]
) -> None:
    # A misspelled line item: no lexeme matches and it is not a name, so nothing corrects
    # it, but its character n-grams are close to the right document's.
    body = await find(client, "gyroscpe modlue", mode="lexical")
    assert (ids(body), body["interpreted"]["corrections"]) == ([], {})
    body = await find(client, "gyroscpe modlue", mode="semantic")
    assert body["mode"] == "semantic"
    assert body["hits"][0]["job_id"] == library["nw_dock"]
    assert body["hits"][0]["matched"] == {"semantic": 1}
    assert body["hits"][0]["similarity"] > body["hits"][1]["similarity"]
    # Semantic mode on its own does not rewrite the query.
    body = await find(client, "Nortwind Tradrs", mode="semantic")
    assert body["interpreted"]["corrections"] == {}
    northwind = {library["nw_dock"], library["nw_paper"], library["nw_ink"]}
    assert set(ids(body)[:3]) == northwind


async def test_vector_search_settings_last_for_one_transaction_only(
    sessionmaker: Sessions, api_key: ApiKey, embedder: Recording, library: dict[str, str]
) -> None:
    from docai.search import retrieve
    from docai.search.query import parse

    names = ("plan_cache_mode", "enable_indexscan", "hnsw.iterative_scan", "hnsw.ef_search")

    async def show(session: AsyncSession) -> dict[str, str]:
        return {name: await session.scalar(text(f"SHOW {name}")) for name in names}

    scope, query = retrieve.Scope(api_key.id), parse("espresso")
    async with sessionmaker() as session:
        # What the server starts with differs by pgvector version (1.0 turned iterative
        # scans on by default), so the checks are against these, not against literals.
        before = await show(session)
        assert (before["plan_cache_mode"], before["enable_indexscan"]) == ("auto", "on")
        await session.rollback()

        # A caller with few index entries: every one of them is compared, no vector index.
        await retrieve.semantic(session, scope, query, embedder, 10)
        assert await show(session) == before | {
            "plan_cache_mode": "force_custom_plan",
            "enable_indexscan": "off",
        }
        await session.rollback()
        # The connection goes back to the pool as it came.
        assert await show(session) == before
        await session.rollback()

        # A caller above the limit: the index, searched wide, continuing past other
        # tenants' rows until it has enough. Never a cached generic plan in either case.
        await retrieve.semantic(session, scope, query, embedder, 10, exact_scan_max_chunks=0)
        assert await show(session) == before | {
            "plan_cache_mode": "force_custom_plan",
            "hnsw.iterative_scan": "relaxed_order",
            "hnsw.ef_search": "200",
        }
        await session.rollback()
        await retrieve.semantic(
            session, scope, query, embedder, 10, exact_scan_max_chunks=0, iterative=False
        )
        assert (await show(session))["hnsw.iterative_scan"] == "off"
        await session.rollback()
        assert await show(session) == before


async def test_the_vector_index_keeps_going_past_other_tenants_rows(
    sessionmaker: Sessions, api_key: ApiKey, embedder: Recording, library: dict[str, str]
) -> None:
    from docai.search import retrieve
    from docai.search.query import parse

    # More of another tenant's documents near the query than one pass of the index returns.
    names = [
        "Alder",
        "Birch",
        "Cedar",
        "Dune",
        "Elm",
        "Fjord",
        "Grove",
        "Harbor",
        "Isle",
        "Juniper",
        "Kestrel",
        "Larch",
        "Marsh",
        "Nimbus",
        "Orchard",
        "Pine",
        "Quarry",
        "Ridge",
        "Summit",
        "Tundra",
    ]
    async with sessionmaker() as session:
        other = await ensure_key(session, OTHER_KEY, "other")
        documents = [
            Document(
                api_key_id=other.id,
                filename="r.pdf",
                content_type="application/pdf",
                size_bytes=1,
                sha256=hashlib.sha256(uuid.uuid4().bytes).hexdigest(),
                storage_key=f"test/{uuid.uuid4()}",
            )
            for _ in range(260)
        ]
        session.add_all(documents)
        session.add_all(
            Job(
                api_key_id=other.id,
                document=document,
                status=JobStatus.completed,
                doc_type="receipt",
                result={
                    "doc_type": "receipt",
                    "data": receipt(
                        f"{names[i % 13]} {names[i % 7 + 13]} Espresso Bar {i}",
                        5.0 + i,
                        "2026-03-11",
                        "Espresso",
                        f"{names[i % 11]} blend",
                    ),
                },
                reviews=[],
            )
            for i, document in enumerate(documents)
        )
        await session.commit()
    assert (await reindex(sessionmaker, embedder, api_key_ids=[other.id]))["indexed"] == 260

    scope, query, mine = retrieve.Scope(api_key.id), parse("espresso"), len(library)
    cafes = {library["cafe"], library["cafe_eur"]}

    async def indexed(session: AsyncSession, **options: Any) -> list[uuid.UUID]:
        # With sorting off, walking the vector index is the only plan that gives the order.
        await session.execute(text("SET LOCAL enable_sort = off"))
        rows = await retrieve.semantic(
            session, scope, query, embedder, mine, exact_scan_max_chunks=0, **options
        )
        await session.rollback()
        return [row[1] for row in rows]

    async with sessionmaker() as session:
        exact = [r[1] for r in await retrieve.semantic(session, scope, query, embedder, mine)]
        await session.rollback()
        single = await indexed(session, iterative=False)
        iterative = await indexed(session)
    # (Documents whose vectors point away from the query are never returned.)
    assert {str(job_id) for job_id in exact[:2]} == cafes and len(exact) > 2
    # One pass (pgvector's default before 1.0): the index's nearest rows are mostly the other
    # tenant's, the filter removes them, and the caller gets a short page although it has
    # more documents.
    assert len(single) < len(exact)
    # An iterative scan goes on past them. The index is approximate, so it may still miss
    # a row the exact scan returns; it never returns one the exact scan would not.
    assert len(single) < len(iterative) >= len(exact) - 1
    assert set(iterative) <= set(exact)


async def test_id_numbers_are_not_searchable(
    client: httpx.AsyncClient, library: dict[str, str]
) -> None:
    assert ids(await find(client, "passport Asha Verma", mode="lexical")) == [library["passport"]]
    body = await find(client, "P1234567", mode="lexical")
    assert ids(body) == []
    for q in ("1991-06-02", "1991"):
        assert library["passport"] not in ids(
            await find(client, q, interpret="false", mode="lexical")
        )


async def test_a_long_document_is_one_result_showing_the_passage_that_matched(
    client: httpx.AsyncClient, sessionmaker: Sessions, api_key: ApiKey, embedder: Recording
) -> None:
    statement = {
        "bank_name": "Riverside Federal Bank",
        "account_holder": "Mei Tanaka",
        "currency": "USD",
        "period_start": "2026-02-01",
        "period_end": "2026-02-28",
        "closing_balance": 2310.42,
        "transactions": [
            {
                "date": "2026-02-03",
                "description": f"Card purchase number {i} at the corner shop",
                "amount": -9.5,
            }
            for i in range(80)
        ]
        + [
            {
                "date": "2026-02-27",
                "description": "Wire transfer to Halvorsen Marine",
                "amount": -750.0,
            }
        ],
    }
    job_id = await seed(sessionmaker, api_key, "bank_statement", statement, embedder=embedder)
    assert len(await chunks(sessionmaker, job_id)) > 3
    body = await find(client, "Halvorsen Marine")
    assert ids(body) == [str(job_id)]
    assert "**Halvorsen**" in body["hits"][0]["snippet"]
    assert len((await find(client, "Riverside statements"))["hits"]) == 1


async def test_limit_is_respected_and_capped(
    client: httpx.AsyncClient, sessionmaker: Sessions, api_key: ApiKey, embedder: Recording
) -> None:
    for i in range(55):
        await seed(
            sessionmaker,
            api_key,
            "receipt",
            receipt("Corner Grocer", 5.0 + i, "2026-03-11", "Oat milk"),
            embedder=None,
        )
    assert len((await find(client, "oat milk", mode="lexical"))["hits"]) == 10
    assert len((await find(client, "oat milk", mode="lexical", limit=3))["hits"]) == 3
    assert len((await find(client, "oat milk", mode="lexical", limit=200))["hits"]) == 50
    assert len((await find(client, "receipts", limit=200))["hits"]) == 50


# -- who can see what --------------------------------------------------------------------------


async def test_search_never_crosses_api_keys(
    client: httpx.AsyncClient,
    sessionmaker: Sessions,
    api_key: ApiKey,
    embedder: Recording,
    library: dict[str, str],
) -> None:
    async with sessionmaker() as session:
        other = await ensure_key(session, OTHER_KEY, "other")
    theirs = await seed(
        sessionmaker,
        other,
        "invoice",
        invoice("INV-2041", "Northwind Traders", 1284.50, "2026-03-14", "USB-C dock"),
        embedder=embedder,
    )
    as_other = {"Authorization": f"Bearer {OTHER_KEY}"}
    for q, params in [
        ("Northwind", {"mode": "lexical"}),
        ("Northwind", {"mode": "semantic"}),
        ("INV-2041", {}),
        ("invoices over $1000", {}),
    ]:
        mine = ids(await find(client, q, **params))
        assert mine and str(theirs) not in mine, q
        r = await client.get("/v1/search", params={"q": q, **params}, headers=as_other)
        assert [h["job_id"] for h in r.json()["hits"]] == [str(theirs)], q


async def test_demo_visitors_only_search_their_own_uploads(
    client: httpx.AsyncClient, sessionmaker: Sessions, embedder: Recording
) -> None:
    async with sessionmaker() as session:
        demo = (await session.scalars(select(ApiKey).where(ApiKey.kind == "demo"))).one()
    data = invoice("INV-1", "Northwind Traders", 10.0, "2026-03-14", "Stapler")
    a = await seed(sessionmaker, demo, "invoice", data, embedder=embedder, visitor="visitor-a")
    b = await seed(sessionmaker, demo, "invoice", data, embedder=embedder, visitor="visitor-b")
    auth = {"Authorization": f"Bearer {DEMO_KEY}"}

    r = await client.get("/v1/search", params={"q": "Northwind"}, headers=auth)
    assert r.status_code == 400  # a demo key without a visitor would see everyone's uploads
    for visitor, own in (("visitor-a", a), ("visitor-b", b)):
        for q in ("Northwind stapler", "invoices", "INV-1"):
            r = await client.get(
                "/v1/search", params={"q": q}, headers={**auth, "X-DocAI-Visitor": visitor}
            )
            assert [h["job_id"] for h in r.json()["hits"]] == [str(own)], (visitor, q)
    r = await client.get(
        "/v1/search", params={"q": "Northwind"}, headers={**auth, "X-DocAI-Visitor": "visitor-c"}
    )
    assert r.json()["hits"] == []


async def test_requests_are_validated(client: httpx.AsyncClient, api_key: ApiKey) -> None:
    assert (await client.get("/v1/search")).status_code == 422
    assert (await client.get("/v1/search", params={"q": ""})).status_code == 422
    assert (await client.get("/v1/search", params={"q": "x" * 501})).status_code == 422
    assert (await client.get("/v1/search", params={"q": "x", "mode": "magic"})).status_code == 422
    assert (
        await client.get("/v1/search", params={"q": "x", "currency": "dollars"})
    ).status_code == 422
    assert (
        await client.get("/v1/search", params={"q": "x"}, headers={"Authorization": "Bearer no"})
    ).status_code == 401
    # Query syntax is data, not syntax.
    for hostile in ("a' | 'b", "x:* & !y", "(((", "\\", "%_", "'; DROP TABLE jobs; --"):
        assert (await find(client, hostile))["hits"] == []


async def test_without_an_embedding_provider_search_is_lexical(
    app_client: httpx.AsyncClient, sessionmaker: Sessions, api_key: ApiKey
) -> None:
    job_id = await seed(
        sessionmaker,
        api_key,
        "receipt",
        receipt("Bean There Cafe", 12.4, "2026-03-11", "Espresso"),
        embedder=None,
    )
    body = await find(app_client, "espresso")
    assert (body["mode"], body["embedding"]) == ("lexical", None)
    assert ids(body) == [str(job_id)]
    for mode in ("semantic", "hybrid"):
        r = await app_client.get("/v1/search", params={"q": "espresso", "mode": mode})
        assert r.status_code == 400
        assert "embedding provider" in r.json()["detail"]


# -- keeping the index in step -----------------------------------------------------------------


async def test_review_updates_the_index(
    client: httpx.AsyncClient,
    sessionmaker: Sessions,
    api_key: ApiKey,
    indexing_worker: Worker,
    embedder: Recording,
    dataset: dict[str, Any],
) -> None:
    sample = dataset["invoice_05"]  # Northwind Traders; its printed total does not add up
    job = (await submit(client, sample.render(), sample.filename)).json()
    await indexing_worker.run_once()
    body = await find(client, "Northwind")
    assert [(h["job_id"], h["status"]) for h in body["hits"]] == [(job["id"], "needs_review")]

    queued = (await client.get("/v1/review")).json()["items"][0]
    fixed = {
        **queued["result"]["data"],
        "vendor_name": "Southwind Supply",
        "total": round(sample.truth["total"] - 100, 2),
    }
    r = await client.post(
        f"/v1/review/{job['id']}",
        json={"decision": "correct", "reviewer": "qa", "corrected_data": fixed},
    )
    assert r.status_code == 200, r.text
    # Gone under its old name, and "Northwind" is not taken for a misspelling of the new one.
    body = await find(client, "Northwind", mode="lexical")
    assert (ids(body), body["interpreted"]["corrections"]) == ([], {})
    [hit] = (await find(client, "Southwind"))["hits"]
    assert (hit["status"], hit["party"], hit["amount"]) == (
        "completed",
        "Southwind Supply",
        fixed["total"],
    )


@pytest.mark.parametrize("decision", ["approve", "reject"])
async def test_review_decisions(
    client: httpx.AsyncClient,
    sessionmaker: Sessions,
    api_key: ApiKey,
    embedder: Recording,
    decision: str,
) -> None:
    job_id = await seed(
        sessionmaker,
        api_key,
        "receipt",
        receipt("Bean There Cafe", 12.4, "2026-03-11", "Espresso"),
        embedder=embedder,
        status=JobStatus.needs_review,
    )
    embedded = embedder.count("document")
    r = await client.post(f"/v1/review/{job_id}", json={"decision": decision, "reviewer": "qa"})
    assert r.status_code == 200, r.text
    hits = (await find(client, "espresso"))["hits"]
    if decision == "approve":
        assert [(h["job_id"], h["status"]) for h in hits] == [(str(job_id), "completed")]
        # Same text, so the stored vectors were kept: nothing was embedded again.
        assert embedder.count("document") == embedded
        assert all(c.embedding is not None for c in await chunks(sessionmaker, job_id))
    else:
        assert hits == []
        assert await chunks(sessionmaker, job_id) == []


async def test_deleting_a_job_removes_it_from_search(
    client: httpx.AsyncClient, library: dict[str, str], sessionmaker: Sessions
) -> None:
    assert library["cafe"] in ids(await find(client, "espresso"))
    assert (await client.delete(f"/v1/jobs/{library['cafe']}")).status_code == 204
    assert library["cafe"] not in ids(await find(client, "espresso"))
    assert await chunks(sessionmaker, uuid.UUID(library["cafe"])) == []


async def test_index_job_outcomes(
    sessionmaker: Sessions, api_key: ApiKey, embedder: Recording
) -> None:
    data = receipt("Bean There Cafe", 12.4, "2026-03-11", "Espresso")
    job_id = await seed(sessionmaker, api_key, "receipt", data, embedder=embedder, index=False)
    assert await index_job(sessionmaker, job_id, embedder) == "indexed"
    assert await index_job(sessionmaker, job_id, embedder) == "unchanged"
    assert embedder.count("document") == 1
    assert await index_job(sessionmaker, uuid.uuid4(), embedder) == "gone"

    failed = await seed(
        sessionmaker,
        api_key,
        "receipt",
        data,
        embedder=embedder,
        index=False,
        status=JobStatus.failed,
    )
    nothing = await seed(sessionmaker, api_key, "receipt", None, embedder=embedder, index=False)
    for job in (failed, nothing):
        assert await index_job(sessionmaker, job, embedder) == "removed"
        assert await chunks(sessionmaker, job) == []

    # Another provider (or none) is a different index entry, not the same one.
    assert await index_job(sessionmaker, job_id, None) == "indexed"
    [chunk] = await chunks(sessionmaker, job_id)
    assert (chunk.embedding, chunk.embedding_model) == (None, None)


async def test_a_failed_embedding_leaves_the_document_findable_by_its_words(
    client: httpx.AsyncClient, sessionmaker: Sessions, api_key: ApiKey, embedder: Recording
) -> None:
    embedder.fail = {"document"}
    job_id = await seed(
        sessionmaker,
        api_key,
        "receipt",
        receipt("Bean There Cafe", 12.4, "2026-03-11", "Espresso"),
        embedder=embedder,
    )
    [chunk] = await chunks(sessionmaker, job_id)
    assert chunk.embedding is None
    body = await find(client, "espresso")
    assert ids(body) == [str(job_id)]
    assert body["hits"][0]["matched"] == {"lexical": 1}

    # The repair pass notices the missing vectors once the provider is back.
    embedder.fail = set()
    assert await reindex(sessionmaker, embedder, stale_only=True) == {"indexed": 1}
    [chunk] = await chunks(sessionmaker, job_id)
    assert chunk.embedding is not None and len(chunk.embedding) == 384
    assert (await find(client, "espreso", mode="semantic"))["hits"][0]["job_id"] == str(job_id)
    assert await reindex(sessionmaker, embedder, stale_only=True) == {}


async def test_search_degrades_when_the_provider_is_down_at_query_time(
    client: httpx.AsyncClient, library: dict[str, str], embedder: Recording
) -> None:
    embedder.fail = {"query"}
    body = await find(client, "Northwind gyroscope")
    assert body["mode"] == "lexical"
    assert body["embedding"] is None
    assert "embedding provider unavailable" in body["degraded"]
    assert ids(body)[0] == library["nw_dock"]
    r = await client.get("/v1/search", params={"q": "Northwind", "mode": "semantic"})
    assert r.status_code == 503


async def test_a_job_that_changes_while_it_is_embedded_is_indexed_from_its_new_content(
    sessionmaker: Sessions, api_key: ApiKey, embedder: Recording
) -> None:
    job_id = await seed(
        sessionmaker,
        api_key,
        "receipt",
        receipt("Bean There Cafe", 12.4, "2026-03-11", "Espresso"),
        embedder=embedder,
        index=False,
    )

    async def reviewer_corrects_it() -> None:
        async with sessionmaker() as session:
            await session.execute(
                update(Job)
                .where(Job.id == job_id)
                .values(result={"data": receipt("Tea House", 7.0, "2026-03-12", "Oolong")})
            )
            await session.commit()

    embedder.before = reviewer_corrects_it
    assert await index_job(sessionmaker, job_id, embedder) == "indexed"
    [chunk] = await chunks(sessionmaker, job_id)
    assert "Tea House" in chunk.text and "Bean There" not in chunk.text
    assert chunk.party == "Tea House"
    assert embedder.count("document") == 2  # the first embedding was thrown away
    assert await index_job(sessionmaker, job_id, embedder) == "unchanged"


async def test_repair_pass_finds_exactly_what_is_out_of_date(
    sessionmaker: Sessions, api_key: ApiKey, embedder: Recording
) -> None:
    data = receipt("Bean There Cafe", 12.4, "2026-03-11", "Espresso")
    current = await seed(sessionmaker, api_key, "receipt", data, embedder=embedder)
    missing = await seed(sessionmaker, api_key, "receipt", data, embedder=embedder, index=False)
    other_model = await seed(sessionmaker, api_key, "receipt", data, embedder=None)
    changed = await seed(sessionmaker, api_key, "receipt", data, embedder=embedder)
    touched = await seed(sessionmaker, api_key, "receipt", data, embedder=embedder)
    rejected = await seed(sessionmaker, api_key, "receipt", data, embedder=embedder)
    await seed(sessionmaker, api_key, "receipt", None, embedder=embedder)  # nothing to index
    await seed(sessionmaker, api_key, "receipt", data, embedder=embedder, status=JobStatus.failed)
    async with sessionmaker() as session:
        await session.execute(
            update(Job)
            .where(Job.id == changed)
            .values(result={"data": receipt("Tea House", 7.0, "2026-03-12")})
        )
        await session.commit()
        # A write that changes no content (as a retried webhook bookkeeping update would).
        await session.execute(update(Job).where(Job.id == touched).values(error=None))
        await session.execute(update(Job).where(Job.id == rejected).values(status=JobStatus.failed))
        await session.commit()

    before = len(embedder.calls)
    assert await reindex(sessionmaker, embedder, stale_only=True) == {
        "indexed": 3,  # missing, other_model, changed
        "unchanged": 1,  # touched
        "removed": 1,  # rejected
    }
    # One embedding call for the whole batch, covering only the documents that needed it
    # (two of the three have the same text, so two texts).
    assert embedder.calls[before:] == [("document", 2)]
    assert (await chunks(sessionmaker, changed))[0].party == "Tea House"
    assert (await chunks(sessionmaker, other_model))[0].embedding_model == embedder.name
    assert len(await chunks(sessionmaker, missing)) == 1
    assert await chunks(sessionmaker, rejected) == []
    assert len(await chunks(sessionmaker, current)) == 1
    # Everything is current now, including the job that was only touched.
    assert await reindex(sessionmaker, embedder, stale_only=True) == {}
    assert await reindex(sessionmaker, embedder, stale_only=True, limit=0) == {}


async def test_full_reindex_rebuilds_and_respects_its_limit(
    sessionmaker: Sessions, api_key: ApiKey, embedder: Recording
) -> None:
    data = receipt("Bean There Cafe", 12.4, "2026-03-11", "Espresso")
    jobs = [await seed(sessionmaker, api_key, "receipt", data, embedder=embedder) for _ in range(5)]
    async with sessionmaker() as session:
        await session.execute(delete(SearchChunk))
        await session.commit()
    assert await reindex(sessionmaker, embedder, limit=2, batch=1) == {"indexed": 2}
    assert await reindex(sessionmaker, embedder, batch=2) == {"indexed": 3, "unchanged": 2}
    async with sessionmaker() as session:
        assert await session.scalar(select(func.count()).select_from(SearchChunk)) == len(jobs)
    # Switching the provider off rewrites every entry without vectors.
    assert await reindex(sessionmaker, None) == {"indexed": 5}


async def test_the_worker_repairs_the_index_in_its_maintenance_loop(
    sessionmaker: Sessions, api_key: ApiKey, indexing_worker: Worker
) -> None:
    job_id = await seed(
        sessionmaker,
        api_key,
        "receipt",
        receipt("Bean There Cafe", 12.4, "2026-03-11", "Espresso"),
        embedder=None,
        index=False,
    )
    async with httpx.AsyncClient() as http:
        await indexing_worker._maintenance(http)
        assert len(await chunks(sessionmaker, job_id)) == 1
        # Not again until the interval has passed.
        async with sessionmaker() as session:
            await session.execute(delete(SearchChunk))
            await session.commit()
        await indexing_worker._maintenance(http)
        assert await chunks(sessionmaker, job_id) == []
