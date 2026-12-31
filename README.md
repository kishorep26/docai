# DocAI: Document Intelligence API

Upload a document (PDF or image: invoices, receipts, ID cards, bank statements, generic forms)
and get **validated, structured JSON** back. An LLM reads the document; deterministic code
checks what it read (totals add up, dates are valid, ID checksums pass, required fields are
present), scores confidence from observable signals, and routes anything doubtful to a human
review queue. Results are delivered by polling or by signed webhooks, and processed
documents can be searched in plain language ("invoices from Northwind over $500 in March").

**Live demo:** <https://docai-web-eight.vercel.app> (free Vercel deployment, Groq as the LLM).
Upload a document or pick a sample and see the extracted fields, the checks and the confidence.

> **Status:** the full pipeline, API, worker, review queue, webhooks and web playground run and
> are covered by tests using a deterministic offline provider, including the serverless
> (Vercel) mode. A Groq-backed demo is live on Vercel (link above). The Groq provider has run
> live on part of the eval set (4 of 18 documents, see [Evals](#evals)); the Claude provider has
> only been tested against a mocked HTTP transport, so there are no Claude numbers yet.
> [Search](#search) is built, tested and measured on a generated corpus; the hosted demo runs
> its word search (no embedding provider on the free tier).

This repository started as a 2021 Flask tool for resizing Aadhaar/PAN card photos. That code is
archived in [`legacy/`](legacy/NOTE.md); its resize/compress features were ported into the new
service as `/v1/preprocess/*` endpoints and its Verhoeff/PAN checks into the validators.

## Architecture

```mermaid
flowchart LR
    client[Client / SDK / Playground] -->|POST /v1/documents<br/>API key, Idempotency-Key| api[FastAPI API]
    api -->|original file| store[(Object storage<br/>local disk or S3)]
    api -->|job row = queue entry| pg[(PostgreSQL)]
    worker[Worker] -->|SELECT ... FOR UPDATE SKIP LOCKED| pg
    worker --> store
    subgraph pipeline[Pipeline in worker]
        direction TB
        pre[Preprocess<br/>sniff type, EXIF-rotate,<br/>downscale, PDF text layer] --> cls[Classify<br/>structured output]
        cls --> ext[Extract<br/>per-type Pydantic schema]
        ext --> val[Validate<br/>business rules]
        val --> conf[Confidence score]
    end
    worker --> pipeline
    pipeline -->|vision / PDF input| llm[LLM provider<br/>Claude or fake]
    conf -->|score >= threshold, no errors| done[completed]
    conf -->|otherwise| review[needs_review]
    review -->|approve / correct / reject| api
    worker -->|outbox rows| hooks[Signed webhooks<br/>HMAC-SHA256, retries]
    client -->|GET /v1/jobs/id| api
    client -->|GET /v1/search| api
    worker -->|index entries<br/>full text + vectors| pg
```

| Concern | Implementation |
|---|---|
| API | FastAPI, Pydantic v2, OpenAPI at `/docs` |
| Auth | API keys (`dai_<prefix>_<secret>`), SHA-256 hashed at rest. Each key is a tenant: it only sees its own documents, jobs and webhooks (there are no per-key permission scopes) |
| Rate limiting | Per-key fixed one-minute window in Postgres (shared across replicas; a client can burst up to 2x the limit across a window boundary), `X-RateLimit-*` + `Retry-After` |
| Idempotency | `Idempotency-Key` header; same key + same request replays the job (200), different request returns 409; race-safe via unique constraint |
| Queue | The `jobs` table, claimed with `FOR UPDATE SKIP LOCKED`. Workers heartbeat a lease; all result writes are fenced on the lease owner, so a reclaimed job is never double-written. Transient LLM errors retry with backoff; a job is failed after `max_attempts` (including crashed workers) |
| Storage | `ObjectStorage` protocol with local-disk and S3-compatible (S3, MinIO, R2) backends |
| LLM | `LLMProvider` protocol; `AnthropicProvider` (default model `claude-opus-5-5`) and a deterministic `FakeProvider` |
| Validation | Pure-Python rules per doc type ([validators.py](src/docai/pipeline/validators.py)) |
| Search | `GET /v1/search` over the extraction results, in the same Postgres: weighted full-text search, spelling correction against document names (trigram index), optional embeddings (pgvector), and filters read out of the query by rules. Index entries are written after each job and re-checked by a repair sweep ([Search](#search)) |
| Webhooks | Transactional outbox, `DocAI-Signature: t=..,v1=..` HMAC, backoff from 30 s to 6 h with jitter (12 attempts, about a day), manual redelivery. SSRF guard: the host is resolved once, every address must be public (NAT64/6to4/IPv4-mapped included), and the request connects to that checked IP with Host/SNI set to the original name |
| Observability | structlog JSON logs with request/job ids and trace ids; OpenTelemetry spans per pipeline stage and LLM call (OTLP export when enabled) |
| Migrations | Alembic (async), checked against the models in CI with `alembic check` |

### Why these choices

- **Postgres as the queue** (instead of Redis + arq): job state, results and queue position
  live in one transactional store, so a job can't be "done" in the queue but missing in the
  database. Document jobs spend seconds in an LLM call, so the queue is nowhere near being
  the bottleneck. Swapping in a dedicated broker later only touches `worker/queue.py`.
- **The LLM reads, code checks.** The model is never asked to do arithmetic or checksums.
  Prompts tell it to report only what is printed and to list fields it is unsure about;
  validators then check totals, balances, dates and ID formats.
- **Explainable confidence heuristic.** The score is a hand-weighted mean of four visible
  components (classification confidence, required-field coverage, model-flagged
  uncertainty, validation result). It is not a calibrated probability. Hard rules also force
  review: any validation *error*, or an uncertain required/money field. Reviewers see why an
  item was routed.
- **Webhooks via an outbox.** Delivery rows are written in the same transaction as the job
  status change, so an event is never emitted for a state that was rolled back. Delivery is
  at-least-once with retries for about a day; after that the delivery is marked `failed`
  and can be re-sent with `POST /v1/webhooks/{id}/redeliver`. HTTP calls are made outside
  any database transaction.

### Claude integration

[`anthropic_provider.py`](src/docai/llm/anthropic_provider.py) uses the official `anthropic`
Python SDK:

- PDFs go in as native `document` blocks and images as `image` blocks (no OCR step).
- **Structured outputs** (`output_config.format`) constrain the reply to the
  per-document-type JSON Schema in [`schemas/documents.py`](src/docai/schemas/documents.py).
  `stop_reason` is checked before the JSON is validated: a `max_tokens` stop fails the job as
  truncated, a `refusal` fails it as refused, and output that doesn't match the schema fails
  it with a clear error.
- **No prompt caching.** Classification and extraction send different output schemas, which
  breaks a shared cached prefix, so a cache breakpoint would only add the cache-write
  premium. The document is therefore paid for twice (once per call). Merging the two stages
  into one call (classify-and-extract with a union schema) is the obvious next optimisation.
- `effort` defaults to `medium` for both calls (`DOCAI_ANTHROPIC_EFFORT`).
- Server-side refusal **fallbacks** are on (`fallbacks="default"`), except for Claude Haiku
  5.5, which has none. When a fallback model answers, the per-model `usage.iterations` are
  costed separately; a model missing from the price table is charged at a worst-case rate
  and flagged `cost_is_upper_bound`, so budgets never undercount. If the whole chain refuses,
  the job fails (status `failed`, error says the model declined) and nothing partial is
  returned.
- The SDK's own retries are off (`max_retries=0`), because every retry is billed. 429/5xx and
  connection errors are retried by the job queue with backoff, at most
  `DOCAI_JOB_MAX_ATTEMPTS` times per job; timeouts are not retried. Provider error text is
  logged, never returned to API clients.
- Token usage, latency, request ids and an estimated cost are stored on every job.

### Free demo provider (Groq)

`DOCAI_LLM_PROVIDER=openai_compat` uses any OpenAI-compatible chat-completions API with
image input and strict JSON-schema output; the default is Groq's `qwen/qwen3.8-27b` (vision +
strict structured outputs, per Groq's docs). It exists so the public demo can run on a free
tier. It is a lower-capability fallback: images only (a PDF is sent as its text layer, and a
scanned PDF is rejected), no server-side fallbacks, no caching. Claude remains the primary,
documented provider.

## Quick start

Requirements: Python 3.12, PostgreSQL 14+, Node 20.9+ (for the web app).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env                          # defaults: fake provider, local storage

createdb docai                                # or point DOCAI_DATABASE_URL elsewhere
alembic upgrade head
uvicorn --factory docai.api.app:create_app --port 8000   # API + docs at /docs
docai worker                                  # in a second terminal

python examples/client.py evals/dataset/invoice_01.pdf   # uses the dev bootstrap key
```

Web playground:

```bash
cp web/.env.example web/.env.local             # set DOCAI_DEMO_API_KEY (same as the API's)
                                               # and DOCAI_COOKIE_SECRET
cd web && npm ci && npm run dev               # http://localhost:3000
```

The API must run with `DOCAI_DEMO_API_KEY` set to the same value. To also get the
review-queue tab locally, set `DOCAI_OPERATOR_API_KEY` in `web/.env.local` to a standard key
(for example the dev bootstrap key). The playground processes jobs inline if the API runs
with `DOCAI_PROCESSING_MODE=inline`; otherwise run `docai worker`.

With Docker (one command, includes Postgres, migrations, API, worker and web):

```bash
docker compose up --build
```

To use Claude, set `DOCAI_LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY` in `.env`.
Create real API keys with `docai create-key --name my-app` (prints the key and its webhook
secret once). `DOCAI_BOOTSTRAP_API_KEY` is a dev convenience and should be empty in production.

More request examples: [`examples/curl.md`](examples/curl.md).

## API overview

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/documents` | Upload a file (+ optional `doc_type`, `webhook_url`); returns a job (202) |
| `GET` | `/v1/jobs/{id}` | Job status, extracted data, validation issues, confidence, usage |
| `GET` | `/v1/jobs` | List jobs (filter by `status`, cursor pagination) |
| `GET` | `/v1/jobs/{id}/document` | Original file (for side-by-side review) |
| `DELETE` | `/v1/jobs/{id}` | Delete the job, its document, reviews, deliveries and stored file |
| `POST` | `/v1/jobs/{id}/process` | Serverless mode: claim and process the job inside this request |
| `GET` | `/v1/review` | Jobs waiting for review, lowest confidence first (cursor pagination) |
| `POST` | `/v1/review/{id}` | `approve`, `correct` (`corrected_data` must match the schema *and* pass the business rules) or `reject`; concurrent reviews are serialised |
| `GET` | `/v1/search` | Find processed documents by their words, by meaning (optional) and by type, amount, date or currency read from the query ([Search](#search)) |
| `GET` | `/v1/jobs/{id}/webhooks` | Webhook delivery attempts for a job |
| `POST` | `/v1/webhooks/{id}/redeliver` | Send a delivery again |
| `POST` | `/v1/preprocess/resize` / `compress` / `normalize` | Stateless image tools |
| `GET` | `/v1/schemas`, `/v1/schemas/{doc_type}` | Supported types and their JSON Schema |
| `GET` | `/healthz`, `/readyz` | Liveness, readiness (database + storage) |

Webhook events: `job.completed`, `job.needs_review`, `job.failed`, `job.reviewed`.

## Search

`GET /v1/search` finds processed documents by what was extracted from them. It searches the
validated extraction results, not raw OCR text, so a query can mix words with conditions on
typed fields, and a reviewer's correction changes what is found.

```bash
curl -s -G $API/v1/search -H "Authorization: Bearer $KEY" \
  --data-urlencode "q=invoices from Orbtial Parts over \$500 in March 2026"
```

```json
{
  "query": "invoices from Orbtial Parts over $500 in March 2026",
  "interpreted": {
    "text": "Orbtial Parts",
    "doc_types": ["invoice"],
    "amount_min": 500.01,
    "amount_max": null,
    "date_from": "2026-03-01",
    "date_to": "2026-03-31",
    "currency": null,
    "corrections": {"orbtial": "orbital"}
  },
  "mode": "lexical",
  "embedding": null,
  "degraded": null,
  "took_ms": 13.3,
  "hits": [
    {
      "job_id": "733dee6e-49c5-4881-8529-3f05719879c6",
      "document_id": "e96b992c-2cea-423a-b4d3-98316535fcee",
      "filename": "invoice_01.pdf",
      "doc_type": "invoice",
      "status": "completed",
      "score": 0.016393,
      "matched": {"lexical": 1},
      "similarity": null,
      "snippet": "Invoice. Invoice number: INV-2144. Vendor: **Orbital** **Parts** Co. Billed to: Harbor Freight Hub. Invoice date",
      "party": "Orbital Parts Co",
      "doc_date": "2026-03-28",
      "amount": 591.96,
      "currency": "USD"
    }
  ]
}
```

That is a real response (five of the sample documents processed by the offline provider, no
embedding provider configured). The query was read as: type `invoice`, amount above 500,
dated in March 2026, words "Orbital Parts", with the misspelled name corrected from the
caller's own vendor names. `interpret=false` matches every word literally, and the explicit
parameters (`doc_type`, `amount_min`, `amount_max`, `date_from`, `date_to`, `currency`)
override what was read. `mode` is `auto` (hybrid when an embedding provider is configured,
otherwise word search), `lexical`, `semantic` or `hybrid`; `limit` is at most 50.

The playground has a search box over the documents you processed in it:

![Search box in the playground: a misspelled vendor, a month and a document type, one result](docs/search-panel.png)

### How it works

Everything is in the same Postgres as the jobs, so there is no second system to keep in step.

- **Index.** When a job finishes, its fields are written as short passages into
  `search_chunks` ([text.py](src/docai/search/text.py)): one for the document's header facts,
  more for long lists of line items or transactions. Each row carries typed columns (type,
  party, identifier, date, amount, currency), a full-text vector in which the document's names
  (vendor, merchant, bank, person, form title) weigh ten times the body, and optionally a
  384-dimension embedding (pgvector).
- **Kept in step with the jobs.** Indexing runs after the job's result is committed. It is
  fenced by a hash of the content under a lock on the job row, so two workers, a reviewer's
  correction or a retry cannot leave an older version in the index. Embeddings are computed
  outside any transaction and reused when a review changes the status but not the text. If the
  embedding provider is down, the passages are stored without vectors and stay findable by
  their words. A repair pass finds entries that are missing, stale or embedded by a different
  model with one query: the worker runs it every five minutes, the serverless deployment in
  its daily cron, and `docai reindex` on demand ([index.py](src/docai/search/index.py)).
- **Query reading.** Rules, not a model, take the document type, amounts ("over $500",
  "between 100 and 200 EUR"), dates ("in March 2026", "last month", "from 2026-01-01 to
  2026-03-31") and currency out of the query and apply them as filters inside every retriever
  ([query.py](src/docai/search/query.py)).
- **Three retrievers** ([retrieve.py](src/docai/search/retrieve.py)): full-text search in
  which any word may match and each word counts by how rare it is among the caller's own
  documents (the weighting BM25 uses; Postgres's `ts_rank` has none); an exact match on
  identifiers that ignores case and punctuation (`INV-2041` and `inv2041` are the same
  invoice, and the number alone matches as a word); and, when configured, nearest neighbours
  of the query's embedding.
- **Spelling.** A query word that occurs in none of the caller's documents is compared with
  the names in them (trigram index, then edit distance) and replaced when one is a letter or
  two away.
- **Ranking.** The lists are merged by reciprocal rank fusion, with one rule on top:
  documents that contain every query word come first. The reason is finding 4 below.
- **Tenancy and privacy.** Every retriever filters by API key, and for the shared demo key by
  visitor, inside the query itself. Word statistics and spelling corrections come only from
  the caller's own documents. ID numbers, dates of birth and addresses on ID cards are never
  copied into the index or sent to an embedding provider.

Embedding providers (`DOCAI_EMBEDDING_PROVIDER`): `none` (word search only, the default),
`fastembed` (a local ONNX model, `BAAI/bge-small-en-v1.5`, installed with
`pip install "docai[embeddings]"`), `openai_compat` (any `/embeddings` endpoint that can
return 384 dimensions) and `hash` (character n-grams, no model, for tests).

### Measured

[`evals/search_eval.py`](evals/search_eval.py) generates a corpus, loads it through the same
indexing code the worker uses, and scores each retriever on queries whose answers are known
from the generator, so no judging model is involved and a run costs nothing. The corpus
([search_corpus.py](evals/search_corpus.py)) has 3,000 documents under the evaluated API key
(3,354 index entries) next to 15,300 documents under six other keys (20,414 entries in all),
and 376 queries of seven kinds:

| kind | queries | example | what answers it |
|---|---:|---|---|
| known item | 60 | `invoice QH-26-4080` | that one invoice |
| entity | 50 | `Norcross Works invoices` | every invoice from that vendor |
| structured | 70 | `Oakhurst Industries invoices in December 2025` | the ones meeting the condition |
| item | 50 | `Ergonomic chair from Orbital Partners` | that vendor's invoices listing the product |
| question | 50 | `how much did we pay Zephyr Industries for the ethernet switch` | the same, asked as a sentence |
| typo | 40 | `Dunmroe Brothers invoices` | every invoice from Dunmore Brothers |
| concept | 56 | `furnishings for the workplace` | the category's invoices; none contains a query word |

The score is nDCG@10 per kind, and "mean" is the mean over the seven kinds. Latency is per
search call, one at a time, from Python on the same laptop as the database.

| system | known item | entity | structured | item | question | typo | concept | mean | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Postgres default: every word must match, `ts_rank` | 0.98 | 1.00 | 0.45 | 1.00 | 0.00 | 0.00 | 0.00 | **0.49** | 0.4 | 0.9 |
| Word search: any word, weighted by rarity and by names | 1.00 | 1.00 | 0.62 | 1.00 | 1.00 | 0.13 | 0.00 | **0.68** | 8.8 | 20.6 |
| + spelling correction | 1.00 | 1.00 | 0.62 | 1.00 | 1.00 | 0.94 | 0.00 | **0.80** | 9.0 | 21.6 |
| + query reading (`GET /v1/search`, no embedding provider) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.95 | 0.00 | **0.85** | 4.3 | 13.4 |
| Hash vectors alone (no model) | 0.51 | 0.69 | 0.37 | 0.96 | 0.93 | 0.26 | 0.02 | **0.53** | 8.6 | 8.8 |
| Dense vectors alone (bge-small) | 0.00 | 0.88 | 0.37 | 0.76 | 0.79 | 0.43 | 0.37 | **0.52** | 13.5 | 14.3 |
| Hybrid with hash vectors | 1.00 | 0.98 | 1.00 | 1.00 | 1.00 | 0.91 | 0.01 | **0.84** | 10.2 | 20.5 |
| Hybrid, plain rank fusion | 0.91 | 0.97 | 0.99 | 0.92 | 0.96 | 0.96 | 0.26 | **0.85** | 15.0 | 25.9 |
| Hybrid without query reading | 1.00 | 1.00 | 0.64 | 1.00 | 1.00 | 0.95 | 0.25 | **0.83** | 21.2 | 34.6 |
| **Hybrid (`GET /v1/search` with an embedding provider)** | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.26 | **0.89** | 14.8 | 27.8 |

Run of 2026-12-31 on PostgreSQL 18.7 with pgvector 1.0.0 (Apple M2, 8 GB). Every number in
this section is in [evals/results/search.json](evals/results/search.json). Document ids are
random, so ties break differently from run to run and scores move by a few thousandths; the
vector index is also built differently each time, which moves its numbers by more.

### What the eval found

1. **Postgres's standard recipe answers half of these queries.** `plainto_tsquery` requires
   every word, so a full-sentence question or one misspelled word returns nothing: it
   returned any result for 51% of the queries. Matching any word and weighting
   words by rarity answers 92%, all but the queries whose words occur nowhere.
2. **Two small rule-based parts carry most of the gain.** Spelling correction takes typo
   queries from 0.13 to 0.94. Reading filters out of the query takes
   structured queries from 0.62 to 1.00 and halves the latency
   (9.0 to 4.3 ms at the median), because the filters shrink what has to
   be ranked. All 70 structured queries were read into the intended filters.
3. **Embeddings alone cannot find an invoice by its number.** Dense vectors score
   0.00 on known-item queries and 0.52 overall. They are the only
   retriever that answers concept queries (0.37).
4. **Textbook rank fusion gives back most of what embeddings add.** It scores
   0.854 against 0.850 for words alone: concept queries go up to
   0.26, but known-item queries fall from 1.00 to 0.91 and item
   queries to 0.92. Rank fusion only sees positions, and nearest-neighbour search
   returns 100 neighbours for any query, so a document with one common word that is also
   somewhere among those 100 outranks the single document containing the invoice number.
   This is how my first hybrid version behaved. The fix is one rule: documents containing
   every query word that occurs in the caller's documents come first. That scores
   0.892 with the exact lookups back at 1.00, and a test in CI checks on a
   600-document corpus that the rule keeps them there and never does worse than plain fusion.
5. **pgvector's index breaks quietly under a tenant filter.** An HNSW index returns its
   nearest rows first and the tenant filter is applied to them afterwards. With one pass
   over the index and the default candidate list (pgvector's defaults until 1.0), asking
   for 100 neighbours for a tenant holding 16% of the index came back short on all 376
   queries, with 7% of the true nearest; for a tenant holding 1.7% it
   found 0.7%. Iterative scans (added in pgvector 0.8 and the default
   since 1.0, released in December 2026) fix the short pages but not the cost: for the
   small tenant they take 13 ms for 96% of the true
   nearest, where comparing the query with all 342 of its rows takes 0.8 ms
   and is exact. So search counts the caller's entries
   first. Up to 10,000 it scans them exactly (6.2 ms for 3,354 rows). Above
   that it lets the planner use the index, with iterative scans and a wider candidate list
   (`ef_search` 800). Forced onto that path, the 16% tenant gets 83% of the
   true nearest in 3.4 ms and an end-to-end score of 0.888 against
   0.892: the approximation costs concept queries (0.24 against
   0.26), the one kind that depends on the neighbours, and nothing else.
6. **A generic query plan makes the same search 4 to 5 times slower.** After a few
   executions Postgres may switch a prepared statement to a generic plan, made without
   knowing the tenant. For the nearest-neighbour query that plan took 34.8 ms
   against 7.5 ms. In this run Postgres's default setting kept the fast plan, but
   that is the planner's estimate to make each time, so search sets
   `plan_cache_mode = force_custom_plan` for that statement.
7. **The model-free vector option is not worth deploying.** Hybrid search with hashed
   character n-grams scores 0.843, no better than word search alone
   (0.850). The `hash` provider stays for tests.
8. **Hybrid search always fills the page.** Its precision@10 is 0.54 against
   0.72 for word search, because nearest neighbours exist for any query. Dropping
   neighbours under a cosine similarity of 0.65 raises precision to 0.61 and lowers the
   mean score to 0.87; the floor is off by default (`DOCAI_SEARCH_MIN_SIMILARITY`).

### Limits

- The corpus is generated from templates: English, clean ground-truth extraction results, no
  OCR errors. The table compares retrievers under equal conditions; it does not predict
  accuracy on real documents.
- The queries come from templates too, and I wrote both the templates and the rules that
  read them, so 70 of 70 on query reading is expected, not a discovery. Typos are one dropped
  letter or one swapped pair in a vendor's name, never its first letter, which the corrector
  requires to match.
- Concept queries are built so that no query word occurs in a relevant document. That is why
  word search scores 0.00 there, and 0.26 is the weakest number of the full
  system: dense vectors alone reach 0.37, and fusing them with weak matches on
  common words costs the difference.
- One embedding model was tried (bge-small, 384 dimensions) and no reranker. Spelling
  correction covers names (vendors, merchants, banks, people, form titles), not line items.
- No tenant with more than 10,000 index entries was loaded. The index path was measured by
  forcing it on the 3,354-entry tenant; left to itself the planner chose the exact scan
  there.
- Latency is one query at a time on a laptop with the database on the same machine. Indexing
  ran at 30 documents per second with the local model on CPU and 126
  without one.
- The `openai_compat` embedding provider has only run against a mocked HTTP transport.
- The hosted demo runs word search only (no embedding provider on the free tier), so the
  hybrid numbers above come from local runs, not from the demo.

## Evals

This section is about extraction; the retrieval eval is under [Search](#search).

`evals/` holds 18 **synthetic, fictional** labelled documents (invoices, receipts, bank
statements, SPECIMEN ID cards, forms) rendered to PDF (with a text layer) and PNG (pixels
only), including two planted errors: an invoice whose printed total doesn't add up and an
Aadhaar-format number with a bad Verhoeff checksum. No real personal data is used.

```bash
python -m evals.generate                      # re-render dataset + labels.jsonl
python -m evals.run_eval --provider fake      # offline baseline
python -m evals.run_eval --provider anthropic # needs ANTHROPIC_API_KEY (costs money)
python -m evals.run_eval --provider openai_compat  # needs GROQ_API_KEY
```

Every report and results file is labelled with the provider and model that produced it
(`evals/results/<provider>-<model>-<timestamp>.json`). Documents whose pipeline errored count
as failures, and a planted error only counts as caught when its specific rule fired.

The runner reports classification accuracy, field-level accuracy (per type and per input
format), how many documents were routed to review, whether the planted errors were caught,
latency p50/p95, tokens and estimated cost.

The runner retries rate-limited calls (HTTP 429) after the provider's `retry-after` plus
jitter, up to a run-wide wait budget (`--max-total-wait`), and reports retries, total wait
and wall time.

**Offline baseline** (provider `fake`, model `rule-based-v1`, 2026-11-28, all 18 documents):

| metric | value |
|---|---|
| classification accuracy | 0.611 |
| field accuracy, all docs | 0.548 |
| field accuracy, PDF / PNG | 0.986 / 0.000 |
| planted errors caught (routed to review + specific rule fired) | 2/2 |
| p50 latency | ~6 ms |

**Live LLM results: incomplete.** Provider `openai_compat`, model `qwen/qwen3.8-27b` on
Groq's free (`on_demand`) tier, 2026-11-28, n=1 run per document, concurrency 1. Two attempts
were made; both were cut short by Groq's rate limits on an API key shared with another
project (7,000 input tokens per minute, and the 200,000 tokens-per-day cap was exhausted
during the second run). Only these documents completed:

| document | field accuracy | routed to review | notes |
|---|---|---|---|
| invoice_01.pdf (run 1) | 1.00 | no | |
| invoice_01.pdf (run 2) | 0.91 | no | only miss: `vendor_address` (see below) |
| invoice_02.pdf (run 2) | 0.91 | no | only miss: `vendor_address` (see below) |
| receipt_04.pdf (run 1) | 0.80 | yes (`line_items_sum`) | `line_items` and `currency` wrong |
| bank_statement_01.pdf (run 1) | 0.93 | yes (`balance_reconciles`) | 1 of 3 transaction amounts matched |

The other 13 documents (all 7 images, both ID cards in PDF, the forms, the planted-error
invoice) were not processed, so there is **no image-input, ID-card or planted-error result
for any LLM yet**, and no Claude result at all. Observed latency for completed documents was
1.8-3.8 s per document (two calls). Token cost was $0 on Groq's free tier (the run reported
an upper-bound estimate because no Groq price was configured).

What this does and doesn't show:
- The two `vendor_address` misses were a ground-truth bug, not a model error: the synthetic
  invoices print the vendor address but labelled it as absent. The labels are fixed (the
  document files are unchanged), so those two documents would score 1.00 under the
  corrected labels, assuming the model returned the printed address verbatim (the run did
  not store predictions; the runner now does).
- Where the model got numbers wrong, the business rules caught it and routed the document
  to review (`line_items_sum`, `balance_reconciles`), which is the behaviour the pipeline is
  designed for. With one receipt and one statement it is not possible to say whether a
  failure mode (for example unit price vs. line amount, or the sign of debits) is
  systematic; that needs the full run.
- To finish the eval, run it with a dedicated key on a day with unused quota (the 18
  documents need roughly 60K tokens: about 1.4K per PDF and 5.5K per image), or with Claude.

Read the baseline honestly: the fake provider is a regex extractor written against these
synthetic templates and it cannot read images at all, so its PDF score says little about
real-world documents and its PNG score is zero by construction. It exists to make the
pipeline testable offline and to give the LLM a baseline to beat. The dataset is also small
and template-based; real accuracy claims would need a larger, messier, real-world set.

## Development

```bash
ruff check . && ruff format --check .         # lint
mypy                                          # strict typing on src/docai
DOCAI_TEST_DATABASE_URL=postgresql+asyncpg://localhost/docai_test pytest -q
python -m evals.search_eval --no-dense --docs 600 --noise-docs 0   # search eval, no model
cd web && npm run lint && npm run typecheck && npm run build
```

Integration tests need a Postgres database with the pgvector extension installed (the
`pgvector/pgvector` image that `docker compose` uses has it). They run the Alembic
migrations, then truncate tables between tests; without `DOCAI_TEST_DATABASE_URL` they are
skipped and only unit tests run. One of them is a floor under search quality: it loads a
600-document corpus and fails if ranking gets worse
([test_search_quality.py](tests/integration/test_search_quality.py)).
CI (`.github/workflows/ci.yml`) runs all of the above on every push against a Postgres
service container, plus `alembic check`, the offline eval, the search eval without the
embedding model, `pip-audit`, `npm audit` and the Docker builds.

Upload limits: the API rejects bodies over `DOCAI_MAX_UPLOAD_MB` while streaming (before the
multipart body is buffered or auth runs), caps PDFs at `DOCAI_MAX_PDF_PAGES`, rejects images
over 40 MP or with multiple frames, and runs image/PDF processing in a worker thread with a
timeout. In production, set the same body limit on the reverse proxy (e.g. nginx
`client_max_body_size`) so oversized uploads never reach Python.

The web app installs TypeScript 7 (`@typescript/native`, which provides `tsc`) next to the
TypeScript 6 JavaScript API (`typescript`), because typescript-eslint and Next's build-time
type check still need the JS API that TypeScript 7 doesn't ship.

```
src/docai/
  api/          FastAPI app, dependencies (auth, rate limit), routes
  core/         settings, logging, tracing, API keys, rate limiting
  db/           SQLAlchemy models and session
  llm/          provider protocol, Anthropic provider, fake provider, prompts
  pipeline/     preprocess, validators, confidence, pipeline orchestration
  schemas/      per-document-type extraction schemas, API models
  search/       index passages, query reading, embeddings, indexing, retrieval and fusion
  storage/      local + S3 object storage
  webhooks/     signing, URL safety, outbox delivery
  worker/       Postgres queue and worker loop
migrations/     Alembic
evals/          synthetic dataset generator, scoring, eval runner; search corpus and eval
examples/       Python client, curl examples
web/            Next.js playground
legacy/         archived Flask app
```

## Deployment

See [docs/deploy.md](docs/deploy.md). Two shapes:

- **Free public demo, all on Vercel:** the FastAPI app (`index.py`) and the Next.js playground
  as two Vercel projects, Neon Postgres (Marketplace), a private Vercel Blob store, and Groq
  or Claude. There is no worker: `POST /v1/jobs/{id}/process` runs the pipeline inside the
  request under the same lease and fencing protocol, an expired lease is reclaimed on the
  visitor's next poll, and a daily cron sweeps stragglers and purges expired data. Demo
  visitors go through the web app's server-side proxy with a restricted demo key, a signed
  cookie limits them to their own jobs, and a daily budget, per-visitor and per-IP quotas,
  sample-result caching and 6-hour retention bound cost and data.
- **Long-running service:** API and `docai worker` from one Docker image on Fly.io, Railway
  or Render (or `docker compose up` locally).

A Groq-backed demo of the Vercel shape is live at <https://docai-web-eight.vercel.app> (two
projects, Neon, private Blob store).

## Security notes

- API keys are stored hashed; webhook secrets are stored in clear text because the server
  must sign with them (encrypt the column, or move to a KMS, before handling regulated data).
- ID cards contain personal data. Logs never include extracted fields, but `result` JSON and
  the original files are stored; set retention and access controls before real use.
- The playground never holds an API key: its server-side route handlers call the API with
  a restricted demo key, and visitors only reach jobs listed in their signed cookie. The
  optional operator mode (`DOCAI_OPERATOR_API_KEY`, review-queue tab) is for local or
  internal use only.
- Demo data (documents, jobs, reviews, deliveries, files) is deleted after
  `DOCAI_RETENTION_HOURS`; `DELETE /v1/jobs/{id}` removes a job immediately.
