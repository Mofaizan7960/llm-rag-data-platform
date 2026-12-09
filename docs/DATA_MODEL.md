# Data Model

All timestamps are **UTC**. Paths are relative to `DATA_DIR` (default `data/`).

## Landing: `landing/tickets/tickets_YYYY-MM-DD.jsonl`

One JSON object per line as exported by the helpdesk. Fields: `ticket_id`, `customer_id`,
`customer_name`, `customer_email`, `plan`, `channel`, `subject`, `body`, `priority`, `status`,
`csat`, `created_at`, `updated_at`, `resolved_at`, `resolution_note`.

## Bronze

### `bronze/tickets/ingest_date=YYYY-MM-DD/<batch_id>.parquet`

| Column | Type | Notes |
|---|---|---|
| *all landing fields* | string | Exactly as received (schema-on-read) |
| `_corrupt_record` | string | The raw line if it was not valid JSON, else NULL |
| `_source_file` | string | Landing file name |
| `_line_no` | string | Line within the file |
| `_batch_id` | string | Pipeline run id that loaded it |
| `_ingested_at` | string | ISO timestamp |

### `bronze/docs/ingest_date=YYYY-MM-DD/<batch_id>.parquet`

`doc_id` (file stem), `source_path`, `raw_content`, `_content_hash`, `_batch_id`, `_ingested_at`.

## Silver

### `silver/tickets.parquet` (one row per ticket, latest version)

| Column | Type | Rule |
|---|---|---|
| `ticket_id` | string | Upper-cased, trimmed; primary key |
| `customer_id` | string | |
| `customer_email_hash` | string | First 16 hex chars of SHA-256(lower(email)), a pseudonym |
| `plan` | string | `free` / `pro` / `business` |
| `channel` | string | `email` / `chat` / `phone` / `web` |
| `status` | string | `open` / `pending` / `resolved` / `closed` |
| `priority` | string | `low` / `medium` / `high` / `urgent` / NULL (helpdesk value) |
| `subject_redacted`, `body_redacted`, `resolution_note_redacted` | string | PII replaced by placeholders |
| `csat` | Int64 | 1-5, else NULL |
| `created_at`, `updated_at`, `resolved_at` | timestamp | Parsed from 3 formats |
| `resolution_hours` | float | `resolved_at - created_at` |
| `pii_entities_redacted` | int | Number of PII entities removed |
| `dq_flags` | string | e.g. `resolved_before_created` |
| `content_hash` | string | Hash of redacted subject + body (enrichment cache key) |
| `_source_file`, `_batch_id`, `_ingested_at` | string | Lineage of the winning version |

### `quarantine/tickets.parquet`

The raw bronze columns plus `_quarantine_reason` ∈ {`corrupt_json`, `missing_ticket_id`,
`invalid_created_at`}.

### `silver/docs.parquet`

`doc_id`, `title` (first H1), `content` (normalised markdown), `word_count`, `_content_hash`,
`_ingested_at`.

## Gold

### `gold/tickets_enriched.parquet`

All silver ticket columns plus:

| Column | Type | Source |
|---|---|---|
| `category` | string | LLM: billing, sync, sharing, security, api, account, mobile, other |
| `priority_llm` | string | LLM: low, medium, high, urgent |
| `sentiment` | string | LLM: negative, neutral, positive |
| `summary` | string | LLM: one sentence, no PII |
| `error_codes` | string | LLM: comma-separated, e.g. `E2002` |
| `churn_risk` | boolean | LLM |
| `enrichment_status` | string | `ok` / `failed` |
| `enrichment_error` | string | Error message for dead-lettered rows |
| `enrichment_model` | string | Model that produced the enrichment |
| `prompt_version` | string | e.g. `ticket-enrichment-v1` |
| `enriched_at` | string | ISO timestamp |

### `gold/kb_chunks.parquet`

| Column | Type | Notes |
|---|---|---|
| `chunk_id` | string | `<doc_id>::<nnn>` or `case::<ticket_id>` |
| `doc_id` | string | Document stem or ticket id |
| `source_type` | string | `doc` or `case` |
| `title`, `section` | string | Heading path for docs, category for cases |
| `text` | string | Chunk text shown to the LLM and users |
| `embed_text` | string | `title > section` header + text (what gets embedded) |
| `chunk_index`, `char_count` | int | |

## Vector store: Qdrant collection `knowledge_base`

One point per chunk: `id = uuid5(chunk_id)`, 384-d cosine vector of `embed_text`, payload =
the `kb_chunks` row.

## Warehouse: `warehouse.duckdb`

| Object | Type | Description |
|---|---|---|
| `fct_tickets` | table | Ticket facts with LLM attributes (input to text-to-SQL) |
| `vw_daily_ticket_metrics` | view | `day, tickets, avg_resolution_hours, avg_csat, negative_share, churn_risk_tickets` |
| `vw_category_summary` | view | `category, tickets, open_tickets, avg_resolution_hours, avg_csat, negative_share, urgent_tickets` |
| `dim_kb_chunks` | table | Chunk catalogue (no text) |
| `ops_llm_calls` | table | `ts, task, provider, model, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, latency_ms, cost_usd, status, stop_reason` |
| `ops_pipeline_runs` | table | `run_id, started_at, finished_at, status, steps` |

Example queries:

```sql
-- Which categories hurt satisfaction the most?
SELECT category, avg_csat, negative_share, tickets
FROM vw_category_summary ORDER BY avg_csat;

-- Where does LLM money go?
SELECT task, COUNT(*) calls, SUM(input_tokens) in_tok, SUM(output_tokens) out_tok,
       ROUND(SUM(cost_usd), 4) usd, ROUND(AVG(latency_ms)) avg_ms
FROM ops_llm_calls GROUP BY task ORDER BY usd DESC;

-- Does the LLM agree with agent-set priorities?
SELECT priority, priority_llm, COUNT(*) FROM fct_tickets
WHERE priority IS NOT NULL GROUP BY ALL ORDER BY 3 DESC;
```

## Data-quality expectations (silver)

| Dataset | Check | Severity |
|---|---|---|
| tickets | row count ≥ 10 | error |
| tickets | `ticket_id` not null, unique, matches `TCK-\d{5}` | error |
| tickets | `created_at` not null | error |
| tickets | `status` in allowed set (no NULLs) | error |
| tickets | `channel`, `plan` in allowed set | warn |
| tickets | `priority` in allowed set | error |
| tickets | `csat` between 1 and 5 | error |
| tickets | `created_at <= resolved_at` | error |
| tickets | no PII in `subject_redacted`, `body_redacted`, `resolution_note_redacted` | error |
| tickets | `priority` null fraction ≤ 30% | warn |
| tickets | `body_redacted` null fraction ≤ 5% | error |
| docs | row count ≥ 1; `doc_id` not null and unique; `content` not null | error |
| docs | `word_count` between 50 and 20,000 | warn |
