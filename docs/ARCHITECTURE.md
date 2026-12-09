# Architecture

This document walks through the platform layer by layer: what each layer stores, which
guarantees it gives, and why it is built that way.

- [1. Goals](#1-goals)
- [2. High-level flow](#2-high-level-flow)
- [3. Sources](#3-sources)
- [4. Bronze: raw and replayable](#4-bronze-raw-and-replayable)
- [5. Silver: clean, conformed, PII-safe](#5-silver-clean-conformed-pii-safe)
- [6. Data-quality gate](#6-data-quality-gate)
- [7. Gold: LLM enrichment](#7-gold-llm-enrichment)
- [8. Knowledge base: chunking, embeddings, vector DB](#8-knowledge-base-chunking-embeddings-vector-db)
- [9. Warehouse and LLMOps](#9-warehouse-and-llmops)
- [10. Serving: router, RAG, text-to-SQL](#10-serving-router-rag-text-to-sql)
- [11. Evaluation](#11-evaluation)
- [12. Orchestration and deployment](#12-orchestration-and-deployment)
- [13. Failure handling and idempotency](#13-failure-handling-and-idempotency)
- [14. Security](#14-security)
- [15. Scaling path](#15-scaling-path)

## 1. Goals

1. Turn two raw sources, **semi-structured tickets** and **unstructured docs**, into trustworthy,
   query-ready data.
2. Use an LLM *inside* the pipeline for work rules can't do well (classification, summarisation),
   with the same rigour as any other transformation.
3. Serve **unstructured questions** with RAG and **structured questions** with SQL, through one
   entry point.
4. Make quality *measurable*: data-quality checks for the data, evaluation metrics for the AI.
5. Run anywhere: laptop with no keys, Docker Compose, Airflow, CI.

## 2. High-level flow

```mermaid
flowchart TB
    L[landing/tickets/*.jsonl] --> I1[ingest_tickets]
    D[sample_data/docs/*.md] --> I2[ingest_docs]
    I1 & I2 --> BR[(bronze/*/ingest_date=YYYY-MM-DD/*.parquet)]
    BR --> SV1[build_silver_tickets] --> ST[(silver/tickets.parquet)]
    BR --> SV2[build_silver_docs] --> SD[(silver/docs.parquet)]
    SV1 -.-> QT[(quarantine/tickets.parquet)]
    ST & SD --> DQ{check_silver<br/>21 expectations}
    DQ -->|pass| EN[enrich_tickets<br/>LLM structured outputs]
    DQ -->|fail| STOP((stop run))
    EN --> GT[(gold/tickets_enriched.parquet)]
    SD & GT --> CH[build_chunks] --> KB[(gold/kb_chunks.parquet)]
    KB --> IX[build_index] --> QD[(Qdrant: knowledge_base)]
    GT & KB --> WH[build_warehouse] --> DB[(warehouse.duckdb)]
```

Each box is one function in [pipeline.py](../src/ragplatform/pipeline.py). Each stage takes
`(settings, run_id)` and returns a small dict of metrics, so the same function runs as a CLI
step, a test fixture, or an Airflow task.

## 3. Sources

| Source | Format | Arrives | Quirks (by design) |
|---|---|---|---|
| Helpdesk tickets | JSON lines, one file per daily export | Appended to `data/landing/tickets/` | Mixed timestamp formats, enum synonyms, CDC updates, duplicates, missing keys, corrupt lines, PII in free text |
| Help-center docs | Markdown | `sample_data/docs/` | Edited in place; re-landed only when content changes |

The generator ([ingestion/generator.py](../src/ragplatform/ingestion/generator.py)) is
deterministic (`--seed`), so every run of the demo produces the same "mess".

## 4. Bronze: raw and replayable

**Contract:** what we received, exactly as received, plus lineage. Never updated, only appended.

- **Schema-on-read:** every field is stored as a string. Typing happens in silver, so a bad
  value never makes ingestion fail, and rules can change later and be replayed over history.
- **Idempotent incremental loads:** `data/_state/manifest.json` stores the SHA-256 of every
  file already loaded. Re-running ingestion loads nothing new; a re-delivered file with new
  content is loaded again.
- **Permissive parsing:** a line that isn't valid JSON is kept in `_corrupt_record` instead of
  being dropped silently (same idea as Spark's `PERMISSIVE` mode).
- **Lineage columns:** `_source_file`, `_line_no`, `_batch_id` (the pipeline run id),
  `_ingested_at`.
- **Partitioning:** `bronze/<source>/ingest_date=YYYY-MM-DD/<batch_id>.parquet` (Hive style),
  so a date range can be reprocessed or deleted cheaply.

## 5. Silver: clean, conformed, PII-safe

**Contract:** one row per business entity, typed, deduplicated, safe to share internally.

Silver is a **full rebuild from bronze** on every run. That keeps it trivially idempotent and
lets you change a cleaning rule and simply re-run. At larger scale this becomes an incremental
`MERGE` into Delta Lake or Iceberg (see [scaling](#15-scaling-path)).

| Step | Implementation |
|---|---|
| Quarantine corrupt rows / missing primary key / unparseable `created_at` | Rows copied *as they arrived in bronze* into `quarantine/tickets.parquet` with `_quarantine_reason` |
| Enum conformance | Explicit mapping tables (`"E-mail"` → `email`, `"Live Chat"` → `chat`, `"biz"` → `business`); unknown values become NULL and are caught by DQ |
| Types | `pd.to_datetime(format="mixed", utc=True)` → naive UTC; CSAT → nullable `Int64`, out-of-range → NULL |
| CDC dedup | Drop exact replays, then keep the **latest version** per `ticket_id` ordered by `updated_at`, `_ingested_at`, file, line |
| Impossible values | `resolved_at < created_at` → value nulled and `dq_flags='resolved_before_created'` (kept, flagged) |
| PII | Free text redacted (`[EMAIL]`, `[PHONE]`, `[CARD]`, `[IP]`, `[SECRET]`, `[NAME]`); email → truncated SHA-256 pseudonym; raw name/email columns dropped |
| Derived | `resolution_hours`, `content_hash` (hash of redacted subject + body) for incremental enrichment |

## 6. Data-quality gate

[processing/quality.py](../src/ragplatform/processing/quality.py) implements a small
expectation framework, in the spirit of Great Expectations, Soda or dbt tests:
`not_null`, `unique`, `matches`, `values_in`, `between`, `ordered`, `no_pii`,
`row_count_between`, `null_fraction_below`.

- `severity="error"` checks fail the run **before** anything reaches the LLM, the vector DB or
  the warehouse. Bad data costs money once it is enriched and causes wrong answers once it is
  indexed.
- `severity="warn"` checks are reported only.
- Each run writes `data/quality/silver_<run_id>.json` for auditability.
- `no_pii` is a governance control: it fails the run if any redacted column still contains an
  email, phone number, valid card number or API token.

## 7. Gold: LLM enrichment

[enrichment/tickets.py](../src/ragplatform/enrichment/tickets.py) sends each ticket's redacted
text to the LLM and gets back a validated `TicketEnrichment` object:

```python
class TicketEnrichment(BaseModel):
    category: Literal["billing", "sync", "sharing", "security", "api", "account", "mobile", "other"]
    priority: Literal["low", "medium", "high", "urgent"]
    sentiment: Literal["negative", "neutral", "positive"]
    summary: str
    error_codes: list[str]
    churn_risk: bool
```

What makes this production-grade rather than a notebook demo:

| Concern | Solution |
|---|---|
| Cost and re-runs | Cache keyed by `(ticket_id, content_hash, prompt_version, model)`. CDC status changes don't re-enrich; edits, prompt changes or model changes do. A second run makes **0** LLM calls (covered by a test). |
| Throughput | Bounded `ThreadPoolExecutor` (`LLM_MAX_CONCURRENCY`); the SDK retries 429/5xx with backoff. |
| Partial failure | A failed row is marked `enrichment_status='failed'` with the error (dead-letter) and retried next run; the batch keeps going. |
| Output validity | Structured outputs constrain the JSON to the schema; Pydantic validates it again. |
| Lineage | `enrichment_model`, `prompt_version`, `enriched_at` on every row. |
| Cost/latency control | `effort="low"` for bulk classification; the stable system prompt carries `cache_control`. |

## 8. Knowledge base: chunking, embeddings, vector DB

```mermaid
flowchart LR
    MD[silver/docs] --> SEC[split by headings] --> REC[recursive split<br/>800 chars, 120 overlap] --> HDR[prefix 'Title > Section']
    TK[gold tickets<br/>resolved + enriched] --> CASE[case chunks<br/>summary + resolution]
    HDR & CASE --> KB[(kb_chunks.parquet)]
    KB --> E[bge-small<br/>384-d, normalised] --> Q[(Qdrant<br/>cosine)]
    KB --> B[BM25 index<br/>built in memory at query time]
```

- **Two kinds of knowledge:** documentation chunks (authoritative policy) and *past cases*
  (resolved tickets: summary plus resolution). Cases are capped at 2 per answer and
  de-duplicated by subject, so the 180 similar tickets can't crowd out the docs.
- **Idempotent indexing:** point IDs are UUIDv5 of `chunk_id`. The collection is rebuilt each
  run (fine at this size; the production option is blue/green with aliases).
- **Embedded vs server Qdrant:** with no `QDRANT_URL`, Qdrant runs in-process in
  `data/qdrant` (one process at a time); Compose runs the Qdrant server so the API and pipeline
  can work concurrently.

## 9. Warehouse and LLMOps

[analytics/warehouse.py](../src/ragplatform/analytics/warehouse.py) rebuilds a DuckDB file from
gold with `CREATE OR REPLACE`. It is a derived artifact that is always consistent with the lake
and safe to delete.

| Object | Grain | Purpose |
|---|---|---|
| `fct_tickets` | ticket | Facts and LLM attributes for BI and text-to-SQL |
| `vw_daily_ticket_metrics` | day | Volume, resolution time, CSAT, negative share, churn risk |
| `vw_category_summary` | category | KPIs per LLM category |
| `dim_kb_chunks` | chunk | Knowledge-base catalogue |
| `ops_llm_calls` | LLM call | Task, model, tokens, cache hits, latency, $ cost, stop reason |
| `ops_pipeline_runs` | run | Run history with per-step status |

`ops_llm_calls` treats AI spend as data: `SELECT task, SUM(cost_usd) FROM ops_llm_calls GROUP BY 1`.

## 10. Serving: router, RAG, text-to-SQL

```mermaid
sequenceDiagram
    actor U as User / UI
    participant API as FastAPI /ask
    participant R as Router (LLM)
    participant RAG as RAG pipeline
    participant VDB as Qdrant + BM25
    participant SQL as Text-to-SQL
    participant DB as DuckDB (read-only)
    participant LLM as Claude

    U->>API: question
    API->>R: classify
    R->>LLM: structured RouteDecision
    alt route = docs
        API->>RAG: answer(question)
        opt rewrite
            RAG->>LLM: QueryRewrite (multi-query)
        end
        RAG->>VDB: dense top-20 + BM25 top-20 per query
        VDB-->>RAG: candidates -> RRF fusion -> diversity cap
        opt rerank
            RAG->>LLM: RerankResult (0-3 per passage)
        end
        RAG->>LLM: numbered passages + rules -> answer with [n]
        RAG-->>API: answer, citations, retrieved, timings
    else route = analytics
        API->>SQL: run(question)
        SQL->>LLM: schema + question -> SQLQuery
        SQL->>SQL: sqlglot validation (+ LIMIT)
        SQL->>DB: execute (read-only, no external access)
        alt error
            SQL->>LLM: previous SQL + error -> corrected SQLQuery
        end
        SQL->>LLM: rows -> 1-3 sentence summary
        SQL-->>API: sql, rows, summary
    end
    API-->>U: JSON
```

## 11. Evaluation

[evaluation/evaluate.py](../src/ragplatform/evaluation/evaluate.py) runs the golden set in
[sample_data/eval/golden_qa.jsonl](../sample_data/eval/golden_qa.jsonl) (18 questions with
expected documents and reference answers):

- **Retrieval:** hit rate@k, MRR@k, recall@k at the document level. These are deterministic and
  cheap, so they run in CI as a gate (`--min-hit-rate 0.8`) and in Airflow as a regression check.
- **Generation:** an LLM judge scores faithfulness (supported by context?) and correctness
  (matches the reference?) from 1 to 5 with a structured verdict; plus citation rate.

Use it to compare chunk sizes, embedding models, `RAG_TOP_K`, prompt versions or models
before shipping a change.

## 12. Orchestration and deployment

**Airflow** ([llm_rag_platform_dag.py](../orchestration/airflow/dags/llm_rag_platform_dag.py)):
daily schedule, `max_active_runs=1` (stages are not designed for concurrent writers), retries
with exponential backoff, execution timeouts, and one task per stage. Tasks contain no business
logic; they call `ragplatform.pipeline.run_step`.

**Docker Compose** services:

| Service | Role |
|---|---|
| `qdrant` | Vector DB server (`qdrant/qdrant:v1.20.2`) |
| `pipeline` | One-shot job: generate data + run pipeline; must finish successfully before the API starts |
| `api` | FastAPI on :8000 with a health check |
| `ui` | Streamlit on :8501, starts once the API is healthy |
| `airflow` | Optional (`--profile airflow`), Airflow 3 standalone on :8080 |

**CI** (GitHub Actions): lint → 52 tests → full pipeline run → evaluation gate → upload the DQ
and eval reports as artifacts. It needs no secrets (mock LLM + hashing embedder).

## 13. Failure handling and idempotency

| Failure | Behaviour |
|---|---|
| Same file landed twice | Skipped by the manifest (same SHA-256) |
| Corrupt JSON line | Kept in bronze, quarantined in silver |
| Missing primary key / bad timestamp | Quarantined with a reason |
| DQ error | Run stops before enrichment; JSON report written |
| LLM error on one ticket | Row dead-lettered, retried next run |
| LLM rate limit / 5xx | SDK retries with backoff (`LLM_MAX_RETRIES`) |
| Model declines a request | Server-side fallback model; if still declined, `LLMRefusalError` |
| Truncated output | `stop_reason=max_tokens` → `LLMError` (never parsed half-finished) |
| Unsafe or broken generated SQL | Rejected by the validator or DB; one self-correction attempt |
| Pipeline re-run | Bronze no-op, silver/gold/index/warehouse rebuilt to the same state, enrichment from cache |

## 14. Security

- PII redacted before any LLM, embedding or index step; enforced by a DQ check.
- Secrets only via environment / `.env` (git-ignored); never logged.
- Prompts mark retrieved and user text as data and instruct the model to ignore instructions in it.
- Text-to-SQL: AST allow-list (single `SELECT`, approved tables, no file/system functions) plus
  a read-only DuckDB connection with `enable_external_access=false`.
- The container runs as a non-root user.

## 15. Scaling path

| Today (laptop scale) | At scale |
|---|---|
| pandas + Parquet files | Spark / Polars + Delta Lake or Iceberg, `MERGE INTO` for silver |
| Daily JSONL drops | Kafka + Debezium CDC, streaming bronze |
| Full silver rebuild | Incremental processing on changed partitions |
| Synchronous enrichment | Message Batches API (asynchronous, about 50% cheaper) |
| Collection rebuild | Blue/green indexing behind Qdrant aliases; incremental upserts/deletes |
| BM25 in memory | Qdrant sparse vectors or OpenSearch |
| DuckDB file | Snowflake / BigQuery / MotherDuck with dbt models |
| JSONL LLM logs | OpenTelemetry traces + a metrics store and dashboards |
