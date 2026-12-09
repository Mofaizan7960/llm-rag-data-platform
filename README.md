# LLM RAG Data Platform

[![CI](https://github.com/Mofaizan7960/llm-rag-data-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/Mofaizan7960/llm-rag-data-platform/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

An end-to-end **data engineering platform with LLMs built into the pipeline**. It ingests
messy support tickets and product documentation, cleans them through a **medallion
lakehouse** (bronze → silver → gold), uses an **LLM as an ETL transformation** (structured
classification, sentiment, summarisation), builds a **hybrid-search RAG knowledge base**,
and serves a single assistant that answers product questions with **cited RAG answers** and
business questions with **guarded text-to-SQL**. Quality is measured with an **evaluation
harness (retrieval metrics + LLM-as-judge)**, and every LLM call is tracked for cost and latency
(**LLMOps**).

> **Scenario:** *AcmeCloud* (a fictional file-storage SaaS) has 9 help-center articles and a
> helpdesk that exports tickets daily. Support agents want instant, cited answers, and
> managers want to ask "which category has the worst CSAT?" without writing SQL.

Everything runs **locally, for free, without API keys** (offline mock LLM + local embeddings).
Add an `ANTHROPIC_API_KEY` to switch the LLM steps to **Claude** (`claude-opus-5-5`).

---

## Architecture

```mermaid
flowchart LR
    subgraph Sources
        A1[Helpdesk exports<br/>JSONL, daily, messy]
        A2[Help-center docs<br/>Markdown]
    end

    subgraph Lakehouse["Lakehouse (Parquet)"]
        B[(Bronze<br/>raw, append-only<br/>+ lineage)]
        S[(Silver<br/>typed, deduped CDC,<br/>PII-redacted)]
        Q[(Quarantine)]
        G[(Gold<br/>LLM-enriched tickets<br/>+ KB chunks)]
    end

    subgraph AI["AI layer"]
        LLM{{Claude LLM<br/>structured outputs}}
        EMB[bge-small<br/>embeddings]
        VDB[(Qdrant<br/>vector DB)]
        BM25[BM25 index]
    end

    WH[(DuckDB<br/>warehouse + LLMOps)]
    DQ{Data-quality<br/>gate}

    A1 -->|incremental, idempotent| B
    A2 -->|change detection| B
    B --> S
    B -.corrupt / no PK.-> Q
    S --> DQ --> G
    G <-->|enrichment| LLM
    G -->|chunks| EMB --> VDB
    G --> BM25
    G --> WH

    subgraph Serving
        API[FastAPI]
        UI[Streamlit chat]
        R{LLM router}
        RAG[Hybrid RAG<br/>RRF + citations]
        SQL[Text-to-SQL<br/>validated, read-only]
    end

    UI --> API --> R
    R -->|docs| RAG
    R -->|analytics| SQL
    RAG --> VDB & BM25 & LLM
    SQL --> WH & LLM

    AF[[Airflow DAG]] -.orchestrates.-> B & S & DQ & G & VDB & WH
```

Pipeline: `ingest → silver → quality → enrich → chunk → index → warehouse` (+ `evaluate`).
See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full walkthrough.

## What's inside

### AI / LLM concepts

| Concept | Where | What it does |
|---|---|---|
| **LLM as an ETL step** | [enrichment/tickets.py](src/ragplatform/enrichment/tickets.py) | Classifies every ticket (category, priority, sentiment, summary, error codes, churn risk) |
| **Structured outputs** | [llm/schemas.py](src/ragplatform/llm/schemas.py), [llm/client.py](src/ragplatform/llm/client.py) | JSON constrained to Pydantic schemas: typed objects, not free text |
| **Prompt engineering** | [llm/prompts.py](src/ragplatform/llm/prompts.py) | Versioned prompts, XML-tagged inputs, rubrics, prompt-injection hygiene |
| **Embeddings** | [retrieval/embeddings.py](src/ragplatform/retrieval/embeddings.py) | `BAAI/bge-small-en-v1.5` on CPU (ONNX), asymmetric query/passage encoding |
| **Chunking** | [processing/chunking.py](src/ragplatform/processing/chunking.py) | Heading-aware recursive splitting, overlap, contextual chunk headers |
| **Vector database** | [retrieval/vector_store.py](src/ragplatform/retrieval/vector_store.py) | Qdrant (embedded or server), cosine similarity, idempotent upserts |
| **Hybrid search + RRF** | [retrieval/hybrid.py](src/ragplatform/retrieval/hybrid.py) | Dense + BM25 merged with Reciprocal Rank Fusion; source-diversity caps |
| **RAG with citations** | [retrieval/rag.py](src/ragplatform/retrieval/rag.py) | Grounded answers with `[n]` citations, "I don't know" guardrail |
| **Query rewriting & re-ranking** | [retrieval/rag.py](src/ragplatform/retrieval/rag.py) | Optional LLM multi-query expansion and LLM relevance re-ranking |
| **Text-to-SQL** | [analytics/text_to_sql.py](src/ragplatform/analytics/text_to_sql.py) | Semantic-layer prompt, sqlglot validation, read-only execution, self-correction |
| **Semantic routing** | [assistant.py](src/ragplatform/assistant.py) | LLM decides: RAG (unstructured) or SQL (structured) |
| **LLM-as-judge evaluation** | [evaluation/evaluate.py](src/ragplatform/evaluation/evaluate.py) | Faithfulness & correctness scores + hit rate / MRR / recall |
| **LLMOps** | [llm/client.py](src/ragplatform/llm/client.py) | Tokens, latency and $ cost per call → `ops_llm_calls` table |
| **Reliability** | [llm/client.py](src/ragplatform/llm/client.py) | Effort control, prompt caching, server-side fallbacks, refusal handling, retries |

### Data engineering concepts

| Concept | Where |
|---|---|
| Medallion architecture (bronze / silver / gold) | [ingestion/bronze.py](src/ragplatform/ingestion/bronze.py), [processing/silver.py](src/ragplatform/processing/silver.py) |
| Incremental, idempotent ingestion (file manifest + SHA-256) | [ingestion/bronze.py](src/ragplatform/ingestion/bronze.py) |
| Permissive parsing + quarantine / dead-letter tables | [ingestion/bronze.py](src/ragplatform/ingestion/bronze.py), [processing/silver.py](src/ragplatform/processing/silver.py) |
| CDC deduplication (latest record wins) | [processing/silver.py](src/ragplatform/processing/silver.py) |
| PII redaction and pseudonymisation (data governance) | [processing/pii.py](src/ragplatform/processing/pii.py) |
| Data-quality expectations + pipeline gate | [processing/quality.py](src/ragplatform/processing/quality.py) |
| Incremental LLM enrichment with a content-hash cache | [enrichment/tickets.py](src/ragplatform/enrichment/tickets.py) |
| Dimensional marts in DuckDB | [analytics/warehouse.py](src/ragplatform/analytics/warehouse.py) |
| Orchestration (Airflow 3 TaskFlow DAG) | [orchestration/airflow/dags/](orchestration/airflow/dags/llm_rag_platform_dag.py) |
| Lineage and run metadata | [pipeline.py](src/ragplatform/pipeline.py) |
| Containerisation and CI with an evaluation gate | [Dockerfile](Dockerfile), [docker-compose.yml](docker-compose.yml), [.github/workflows/ci.yml](.github/workflows/ci.yml) |

## Tech stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ |
| LLM | Anthropic Claude (`claude-opus-5-5`) via the official `anthropic` SDK, plus an offline mock |
| Embeddings | FastEmbed (`BAAI/bge-small-en-v1.5`, ONNX, CPU) |
| Vector DB | Qdrant |
| Keyword search | BM25 (`rank-bm25`) |
| Storage / processing | Parquet, pandas, PyArrow |
| Warehouse | DuckDB |
| SQL safety | sqlglot (AST validation) |
| Orchestration | Apache Airflow 3 |
| Serving | FastAPI, Streamlit |
| Tooling | Typer CLI, pytest, ruff, Docker Compose, GitHub Actions |

---

## Quickstart

### 1. Local, offline (no API key needed)

```bash
git clone https://github.com/Mofaizan7960/llm-rag-data-platform.git
cd llm-rag-data-platform
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev,ui]"

ragp generate-data                 # messy helpdesk exports -> data/landing/
ragp run-pipeline                  # bronze -> silver -> DQ -> gold -> index -> warehouse
ragp ask "Can I get a refund on my annual plan renewal?"
ragp ask "How many tickets per category?"
ragp evaluate                      # hit rate, MRR, recall, LLM-as-judge
```

Without credentials the LLM steps use a deterministic **mock** (keyword rules + extractive
answers). Embeddings use the real local model (`bge-small`, ~67 MB downloaded once). For a fully
offline run use `EMBEDDING_PROVIDER=hash`.

### 2. With Claude

```bash
cp .env.example .env
# set ANTHROPIC_API_KEY=...   (or run `ant auth login` and set LLM_PROVIDER=anthropic)
ragp run-pipeline                  # tickets are now enriched by Claude
ragp ask "My photos stopped backing up on Android" --rewrite --rerank
ragp usage                         # tokens and estimated $ per task
```

### 3. Full stack with Docker

```bash
docker compose up --build
# API  -> http://localhost:8000/docs
# UI   -> http://localhost:8501
docker compose --profile airflow up --build   # + Airflow on http://localhost:8080
```

Compose starts Qdrant, runs the pipeline as a one-shot job, then starts the API and the UI.

## Usage

### CLI

```text
ragp generate-data     Generate messy synthetic helpdesk exports
ragp run-pipeline      Run the pipeline (or --steps ingest,silver,...)
ragp ask "..."         Routed question (RAG or SQL); --rewrite --rerank --show-context
ragp search "..."      Hybrid search only: dense rank, BM25 rank, fused RRF score
ragp sql "..."         Text-to-SQL over the warehouse
ragp evaluate          Retrieval + generation evaluation (--min-hit-rate for CI gates)
ragp usage             LLM token / latency / cost by task
ragp serve             FastAPI server
ragp quickstart        Everything above in one go
```

### API

```bash
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "What does error E2002 mean?"}'

curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "Average CSAT by plan"}'

curl "localhost:8000/search?q=webhook%20signature&k=3"
curl localhost:8000/metrics/tickets
curl localhost:8000/ops/llm-usage
```

<details>
<summary>Example <code>/ask</code> response (docs route, offline mock LLM, abbreviated)</summary>

```json
{
  "question": "Can I get a refund on my annual plan renewal?",
  "route": "docs",
  "route_reason": "product / how-to question",
  "answer": "Resolution: Renewal was within the 14-day window for annual plans, so a full refund was issued. [1] Annual plans: you can request a full refund within 14 days of the initial purchase or of an annual renewal. [2]",
  "details": {
    "citations": [
      {"index": 1, "doc_id": "TCK-00186", "title": "Past case TCK-00186: Refund request for annual renewal",
       "section": "billing", "source_type": "case", "score": 0.032018},
      {"index": 2, "doc_id": "plans-and-billing", "title": "Plans and Billing",
       "section": "Refund policy", "source_type": "doc", "score": 0.030303}
    ],
    "queries": ["Can I get a refund on my annual plan renewal?"],
    "grounded": true,
    "steps": {"rewrite": false, "rerank": false, "retrieval_ms": 10, "generation_ms": 1}
  }
}
```

The mock stitches together the best-matching cited sentences (extractive). With Claude the
answer is a fluent, cited synthesis of the same passages.
</details>

## Results

The offline pipeline on the generated dataset (`ragp generate-data`, seed 42):

| Stage | Result |
|---|---|
| Bronze | 289 raw records from 3 daily files (2 corrupt JSON lines kept, not dropped) |
| Silver | **241 tickets**: 44 duplicate / CDC versions collapsed, 4 rows quarantined |
| Data quality | 21 expectations, including "no PII left in redacted text" |
| Gold | 241 enriched tickets; knowledge base of 64 doc chunks + 180 resolved-case chunks |

RAG retrieval on the 18-question golden set ([sample_data/eval/golden_qa.jsonl](sample_data/eval/golden_qa.jsonl)):

| Embeddings | Hit rate@5 | MRR@5 | Recall@5 |
|---|---|---|---|
| `bge-small-en-v1.5` + BM25 (default) | **1.00** | **1.00** | **0.98** |
| Hashing embedder + BM25 (offline CI) | 1.00 | 0.90 | 1.00 |

The golden set is small and hand-written for this demo corpus, so treat these numbers as a
regression baseline rather than a benchmark. CI fails if hit rate drops below 0.8.

## Project structure

```text
llm-rag-data-platform/
├── src/ragplatform/
│   ├── config.py               # env-driven settings (12-factor)
│   ├── pipeline.py             # orchestration of all stages + run log
│   ├── assistant.py            # LLM router: RAG vs text-to-SQL
│   ├── cli.py                  # `ragp` command
│   ├── ingestion/              # source generator, bronze loader (manifest, permissive)
│   ├── processing/             # PII, silver transforms, data quality, chunking
│   ├── llm/                    # Claude client, mock LLM, prompts, output schemas
│   ├── enrichment/             # gold: LLM ticket enrichment (incremental)
│   ├── retrieval/              # embeddings, Qdrant, BM25, hybrid/RRF, indexer, RAG
│   ├── analytics/              # DuckDB warehouse, text-to-SQL
│   ├── evaluation/             # golden-set retrieval metrics + LLM-as-judge
│   ├── api/                    # FastAPI app
│   └── ui/                     # Streamlit chat app
├── orchestration/airflow/      # Airflow 3 DAG + image
├── sample_data/                # help-center docs + evaluation golden set
├── tests/                      # 52 unit/integration tests (offline)
├── docs/                       # architecture, AI concepts, data model
├── Dockerfile, docker-compose.yml, Makefile, .github/workflows/ci.yml
```

## Configuration

All settings live in [config.py](src/ragplatform/config.py) and can be overridden by environment
variables or `.env` (see [.env.example](.env.example)). The most important ones:

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `auto` | `anthropic`, `mock`, or `auto` (Claude if a key is set) |
| `LLM_MODEL` | `claude-opus-5-5` | Claude model ID |
| `LLM_ENRICHMENT_EFFORT` / `LLM_ANSWER_EFFORT` | `low` / `medium` | Reasoning effort per task type |
| `EMBEDDING_PROVIDER` | `fastembed` | `fastembed` (bge-small) or `hash` (offline) |
| `QDRANT_URL` | *(empty)* | Empty = embedded Qdrant in `data/qdrant`; set for server mode |
| `RAG_TOP_K` / `RAG_CANDIDATE_K` | `5` / `20` | Final passages / candidates per retriever |
| `RAG_QUERY_REWRITE` / `RAG_RERANK` | `false` | Enable the optional LLM retrieval steps |

## Testing

```bash
LLM_PROVIDER=mock EMBEDDING_PROVIDER=hash pytest -o addopts="" -q   # 52 tests, ~10 s
ruff check .
```

The tests cover PII redaction, chunking, silver cleaning and CDC, the data-quality gate, RRF
maths, hybrid retrieval on in-memory Qdrant, SQL injection and sandbox escapes (15 blocked
patterns), the Claude request shape (effort, fallbacks, caching, refusals), incremental
re-runs, end-to-end RAG and SQL routing, evaluation, and the HTTP API.
[CI](.github/workflows/ci.yml) runs all of them on every push, plus a full pipeline run and an
evaluation gate.

## Design decisions

- **Mock LLM as a first-class provider.** The whole platform (and CI) runs with no secrets
  or cost, and switching to Claude is a single environment variable.
- **Redact before the LLM.** PII is removed in silver, so prompts, gold tables, embeddings
  and the vector DB never see raw personal data. A DQ check enforces this.
- **The LLM is a transformation, so treat it like one.** Typed outputs, versioned prompts,
  caching by content hash, dead-lettering failed rows, and cost telemetry.
- **Hybrid retrieval over pure vectors.** Support text is full of exact tokens (`E2002`,
  `HTTP 429`) that embeddings blur and BM25 matches perfectly.
- **Routing workflow, not an autonomous agent.** One bounded LLM decision and then
  deterministic code. Cost, latency and failure modes stay predictable.
- **Defence in depth for text-to-SQL.** AST allow-listing *and* a read-only DuckDB connection
  with external access disabled.

## Roadmap (production hardening)

- Swap pandas/Parquet for Spark + Delta Lake / Iceberg with `MERGE` for very large volumes
- Stream ingestion (Kafka / Debezium CDC) instead of daily files
- Use the Message Batches API for bulk enrichment (about 50% cheaper, asynchronous)
- Blue/green re-indexing with Qdrant collection aliases
- NER-based PII detection (e.g. Presidio) for names and addresses not known upfront
- OpenTelemetry tracing and Grafana dashboards over `ops_llm_calls`
- Larger golden set with human-labelled relevance judgments

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): layers, data flow, sequence diagrams, failure handling, scaling
- [docs/AI_CONCEPTS.md](docs/AI_CONCEPTS.md): every AI concept explained, with pointers to the code
- [docs/DATA_MODEL.md](docs/DATA_MODEL.md): table schemas for every layer and the data-quality rules

## License

[MIT](LICENSE)
