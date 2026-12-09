# 🧠 LLM RAG Data Platform

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Claude](https://img.shields.io/badge/LLM-Claude-D97757)
![Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant-DC244C)
![DuckDB](https://img.shields.io/badge/Warehouse-DuckDB-FFF000?logo=duckdb&logoColor=black)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Airflow](https://img.shields.io/badge/Orchestration-Airflow%203-017CEE?logo=apacheairflow&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

An end-to-end **data engineering platform with LLMs inside the pipeline**. It takes messy
support tickets and product documentation, cleans them through a **medallion lakehouse**
(bronze → silver → gold), uses an **LLM as an ETL transformation**, builds a **hybrid-search
RAG knowledge base**, and serves one AI assistant that answers product questions with
**cited RAG answers** and business questions with **guarded text-to-SQL**.

> 💡 Runs **100% locally and free, with no API key** (offline mock LLM + local embeddings).
> Add an `ANTHROPIC_API_KEY` and every LLM step switches to **Claude**.

---

## 📋 Table of Contents

- [🎯 Overview](#-overview)
- [🏗 Architecture](#-architecture)
- [✨ Features](#-features)
- [🧰 Tech Stack](#-tech-stack)
- [📦 Prerequisites](#-prerequisites)
- [🚀 Installation](#-installation)
- [💻 Usage](#-usage)
- [📁 Project Structure](#-project-structure)
- [🧩 Component Descriptions](#-component-descriptions)
- [📊 Data Models](#-data-models)
- [📚 Examples](#-examples)
- [📈 Results](#-results)
- [🔐 Security Features](#-security-features)
- [⚙ Configuration](#-configuration)
- [🧪 Testing](#-testing)
- [🛠 Development](#-development)
- [🚨 Troubleshooting](#-troubleshooting)
- [🗺 Roadmap](#-roadmap)
- [📖 Documentation](#-documentation)

---

## 🎯 Overview

**Scenario:** *AcmeCloud* (a fictional file-storage SaaS company) has a help center with 9
articles and a helpdesk that exports tickets every day. The exports are messy: duplicates,
ticket updates (CDC), corrupt JSON lines, mixed timestamp formats and customer PII.

- 🧑‍💼 **Support agents** want instant answers to customer questions, with sources.
- 📊 **Managers** want to ask *"which category has the worst CSAT?"* without writing SQL.

This platform solves both:

1. **Ingests** the raw exports and docs incrementally (each file is loaded exactly once).
2. **Cleans** them: deduplication, CDC merge, PII redaction, quarantine for bad rows.
3. **Checks** data quality with 21 expectations; the pipeline stops if a critical check fails.
4. **Enriches** every ticket with an LLM (category, priority, sentiment, summary, churn risk).
5. **Indexes** docs and resolved cases into a vector DB + BM25 for hybrid search.
6. **Loads** a DuckDB warehouse for analytics and LLM cost monitoring.
7. **Serves** an assistant that routes each question to **RAG** or **text-to-SQL**.
8. **Evaluates** answer quality with retrieval metrics and an LLM-as-judge.

---

## 🏗 Architecture

```
                 ┌──────────────────────┐      ┌──────────────────────┐
                 │  Helpdesk exports    │      │  Help-center docs    │
                 │  (JSONL, daily,messy)│      │  (Markdown)          │
                 └──────────┬───────────┘      └──────────┬───────────┘
                            │  incremental, idempotent    │
                            ▼                             ▼
   ┌────────────────────────────────────────────────────────────────────────┐
   │  🥉 BRONZE   raw, append-only, lineage columns   ──► 🚫 Quarantine     │
   ├────────────────────────────────────────────────────────────────────────┤
   │  🥈 SILVER   typed · CDC-deduplicated · PII-redacted                   │
   ├────────────────────────────────────────────────────────────────────────┤
   │  ✅ DATA-QUALITY GATE   21 expectations (critical ones stop the run)   │
   ├────────────────────────────────────────────────────────────────────────┤
   │  🥇 GOLD     LLM-enriched tickets  +  knowledge-base chunks            │
   └───────┬──────────────────────┬─────────────────────────┬───────────────┘
           │                      │                         │
           ▼                      ▼                         ▼
   ┌───────────────┐    ┌────────────────────┐    ┌──────────────────────┐
   │ 🤖 Claude LLM │    │ 🔢 bge-small embed │    │ 🦆 DuckDB warehouse  │
   │ (structured   │    │ ──► Qdrant vectors │    │ marts + LLMOps table │
   │  outputs)     │    │ 🔤 BM25 index      │    │                      │
   └───────────────┘    └─────────┬──────────┘    └──────────┬───────────┘
                                  │                          │
                    ┌─────────────┴──────────────────────────┴──────┐
                    │        🧭 Assistant (LLM router)              │
                    │   ├─► 📚 Hybrid RAG  (RRF + citations)        │
                    │   └─► 🧮 Text-to-SQL (validated, read-only)   │
                    └──────────────────────┬────────────────────────┘
                                           │
                       ┌───────────────────┼───────────────────┐
                       ▼                   ▼                   ▼
                  ⚡ FastAPI          💬 Streamlit UI       ⌨️ ragp CLI

        🌀 Airflow DAG orchestrates:  ingest → silver → quality → enrich
                                      → chunk → index → warehouse
```

<details>
<summary><b>Mermaid version of the architecture</b></summary>

```mermaid
flowchart LR
    subgraph Sources
        A1[Helpdesk exports<br/>JSONL, daily, messy]
        A2[Help-center docs<br/>Markdown]
    end

    subgraph Lakehouse["Lakehouse (Parquet)"]
        B[(Bronze<br/>raw + lineage)]
        S[(Silver<br/>typed, deduped,<br/>PII-redacted)]
        Q[(Quarantine)]
        G[(Gold<br/>enriched tickets<br/>+ KB chunks)]
    end

    subgraph AI["AI layer"]
        LLM{{Claude LLM<br/>structured outputs}}
        EMB[bge-small<br/>embeddings]
        VDB[(Qdrant)]
        BM25[BM25 index]
    end

    WH[(DuckDB<br/>warehouse + LLMOps)]
    DQ{Data-quality<br/>gate}

    A1 -->|incremental| B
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
        RAG[Hybrid RAG]
        SQL[Text-to-SQL]
    end

    UI --> API --> R
    R -->|docs| RAG
    R -->|analytics| SQL
    RAG --> VDB & BM25 & LLM
    SQL --> WH & LLM
```
</details>

### 🔄 Request Flow (one question)

1. The user asks a question in the UI, API or CLI.
2. The **router** (one LLM call with a fixed output schema) picks `docs` or `analytics`.
3. **docs →** query is optionally rewritten → dense search (Qdrant) + keyword search (BM25)
   → merged with **Reciprocal Rank Fusion** → optionally re-ranked → LLM writes an answer
   with `[n]` citations, or says it doesn't know.
4. **analytics →** LLM writes SQL from the warehouse schema → SQL is **validated** (AST
   allow-list) → run on a **read-only** connection → if it fails, the LLM gets the error and
   retries once → result is summarized in plain English.
5. Every LLM call is logged with tokens, latency and cost.

---

## ✨ Features

### 🤖 AI / LLM Concepts

| Concept | Where | What it does |
|---|---|---|
| **LLM as an ETL step** | [enrichment/tickets.py](src/ragplatform/enrichment/tickets.py) | Classifies every ticket: category, priority, sentiment, summary, error codes, churn risk |
| **Structured outputs** | [llm/schemas.py](src/ragplatform/llm/schemas.py) | LLM output constrained to Pydantic schemas: typed objects, not free text |
| **Prompt engineering** | [llm/prompts.py](src/ragplatform/llm/prompts.py) | Versioned prompts, XML-tagged inputs, rubrics, prompt-injection hygiene |
| **Embeddings** | [retrieval/embeddings.py](src/ragplatform/retrieval/embeddings.py) | `BAAI/bge-small-en-v1.5` on CPU (ONNX), separate query/passage encoding |
| **Chunking** | [processing/chunking.py](src/ragplatform/processing/chunking.py) | Heading-aware recursive splitting with overlap and context headers |
| **Vector database** | [retrieval/vector_store.py](src/ragplatform/retrieval/vector_store.py) | Qdrant (embedded or server), cosine similarity, idempotent upserts |
| **Hybrid search + RRF** | [retrieval/hybrid.py](src/ragplatform/retrieval/hybrid.py) | Dense + BM25 merged with Reciprocal Rank Fusion, source-diversity cap |
| **RAG with citations** | [retrieval/rag.py](src/ragplatform/retrieval/rag.py) | Grounded answers with `[n]` citations and an "I don't know" guardrail |
| **Query rewriting & re-ranking** | [retrieval/rag.py](src/ragplatform/retrieval/rag.py) | Optional LLM query expansion and LLM relevance re-ranking |
| **Text-to-SQL** | [analytics/text_to_sql.py](src/ragplatform/analytics/text_to_sql.py) | Schema-aware prompt, sqlglot validation, read-only run, self-correction |
| **Semantic routing** | [assistant.py](src/ragplatform/assistant.py) | LLM decides: RAG (unstructured) or SQL (structured) |
| **LLM-as-judge** | [evaluation/evaluate.py](src/ragplatform/evaluation/evaluate.py) | Faithfulness & correctness scores, plus hit rate / MRR / recall |
| **LLMOps** | [llm/client.py](src/ragplatform/llm/client.py) | Tokens, latency and $ cost per call → `ops_llm_calls` table |
| **Reliability** | [llm/client.py](src/ragplatform/llm/client.py) | Effort control, prompt caching, fallbacks, refusal handling, retries |

### 🏭 Data Engineering Concepts

| Concept | Where |
|---|---|
| Medallion architecture (bronze / silver / gold) | [ingestion/bronze.py](src/ragplatform/ingestion/bronze.py), [processing/silver.py](src/ragplatform/processing/silver.py) |
| Incremental, idempotent ingestion (SHA-256 file manifest) | [ingestion/bronze.py](src/ragplatform/ingestion/bronze.py) |
| Permissive parsing + quarantine / dead-letter tables | [ingestion/bronze.py](src/ragplatform/ingestion/bronze.py), [processing/silver.py](src/ragplatform/processing/silver.py) |
| CDC deduplication (latest record wins) | [processing/silver.py](src/ragplatform/processing/silver.py) |
| PII redaction & pseudonymisation | [processing/pii.py](src/ragplatform/processing/pii.py) |
| Data-quality expectations + pipeline gate | [processing/quality.py](src/ragplatform/processing/quality.py) |
| Incremental LLM enrichment with a content-hash cache | [enrichment/tickets.py](src/ragplatform/enrichment/tickets.py) |
| Analytics marts in DuckDB | [analytics/warehouse.py](src/ragplatform/analytics/warehouse.py) |
| Orchestration (Airflow 3 TaskFlow DAG) | [orchestration/airflow/dags/](orchestration/airflow/dags/llm_rag_platform_dag.py) |
| Lineage and pipeline run metadata | [pipeline.py](src/ragplatform/pipeline.py) |
| Containers | [Dockerfile](Dockerfile), [docker-compose.yml](docker-compose.yml) |

---

## 🧰 Tech Stack

| Layer | Technology |
|---|---|
| 🐍 Language | Python 3.11+ |
| 🤖 LLM | Anthropic Claude (`claude-opus-5-5`) via the official `anthropic` SDK, plus an offline mock |
| 🔢 Embeddings | FastEmbed (`BAAI/bge-small-en-v1.5`, ONNX, CPU) |
| 🗄 Vector DB | Qdrant |
| 🔤 Keyword search | BM25 (`rank-bm25`) |
| 🧱 Storage / processing | Parquet, pandas, PyArrow |
| 🦆 Warehouse | DuckDB |
| 🛡 SQL safety | sqlglot (AST validation) |
| 🌀 Orchestration | Apache Airflow 3 |
| ⚡ Serving | FastAPI, Streamlit |
| 🧪 Tooling | Typer CLI, pytest, ruff, Docker Compose |

---

## 📦 Prerequisites

- **Python 3.11+** (3.12 recommended)
- **Git**
- *(optional)* **Docker Desktop**, for the full stack (Qdrant server, API, UI, Airflow)
- *(optional)* an **Anthropic API key**, for real Claude calls. Without one, everything runs
  with the offline mock LLM.

---

## 🚀 Installation

### 1. Clone and set up the project

```bash
git clone https://github.com/Mofaizan7960/llm-rag-data-platform.git
cd llm-rag-data-platform

python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -e ".[dev,ui]"
```

Key packages:

- **anthropic**: Claude SDK (structured outputs, prompt caching)
- **fastembed**: local embedding model (no GPU needed)
- **qdrant-client**: vector database (embedded mode, no server needed)
- **rank-bm25**: keyword search
- **duckdb**: analytics warehouse
- **sqlglot**: SQL parsing and validation for text-to-SQL
- **pandas / pyarrow**: lakehouse processing on Parquet
- **fastapi / streamlit / typer**: API, UI and CLI

### 3. Environment configuration *(optional)*

```bash
cp .env.example .env      # Windows: copy .env.example .env
```

```env
# LLM Configuration
LLM_PROVIDER=auto              # auto = Claude if a key is set, otherwise offline mock
ANTHROPIC_API_KEY=             # leave empty to run offline
LLM_MODEL=claude-opus-5-5

# Embeddings
EMBEDDING_PROVIDER=fastembed   # or "hash" for a fully offline run

# Vector store
QDRANT_URL=                    # empty = embedded Qdrant in data/qdrant
```

> 🔒 `.env` is in `.gitignore`. Never commit your API key.

### 4. Run everything in one command

```bash
ragp quickstart
```

This generates the messy sample data, runs the full pipeline and asks two sample questions.

---

## 💻 Usage

### ⌨️ CLI

```bash
ragp generate-data                 # messy helpdesk exports -> data/landing/
ragp run-pipeline                  # bronze -> silver -> DQ -> gold -> index -> warehouse
ragp ask "Can I get a refund on my annual plan renewal?"
ragp ask "How many tickets per category?"
ragp search "webhook signature"    # hybrid search only: dense rank, BM25 rank, RRF score
ragp sql "Average CSAT by plan"    # text-to-SQL directly
ragp evaluate                      # hit rate, MRR, recall, LLM-as-judge
ragp usage                         # LLM tokens, latency and $ per task
ragp serve                         # FastAPI on http://localhost:8000/docs
```

Useful options:

| Command | Option | Effect |
|---|---|---|
| `ragp run-pipeline` | `--steps ingest,silver` | Run only some steps |
| `ragp ask` | `--route docs\|analytics` | Force a route instead of the LLM router |
| `ragp ask` | `--rewrite --rerank` | Turn on LLM query rewriting and re-ranking |
| `ragp ask` | `--show-context` | Print the retrieved passages |
| `ragp evaluate` | `--min-hit-rate 0.8` | Exit with an error if retrieval quality drops |

### 💬 Streamlit chat UI

```bash
ragp serve                                   # terminal 1
streamlit run src/ragplatform/ui/app.py      # terminal 2 -> http://localhost:8501
```

### ⚡ REST API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/ask` | Routed question (RAG or SQL) |
| POST | `/rag/query` | RAG only |
| GET | `/search?q=...&k=5` | Hybrid search only (no LLM) |
| POST | `/analytics/query` | Text-to-SQL only |
| GET | `/metrics/tickets` | Ticket KPIs from the warehouse |
| GET | `/ops/llm-usage` | LLM tokens / cost by task |
| GET | `/ops/pipeline-runs` | Pipeline run history |

```bash
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "What does error E2002 mean?"}'
```

### 🐳 Full stack with Docker

```bash
docker compose up --build
# API -> http://localhost:8000/docs
# UI  -> http://localhost:8501

docker compose --profile airflow up --build   # + Airflow on http://localhost:8080
```

Compose starts Qdrant, runs the pipeline as a one-shot job, then starts the API and UI.

---

## 📁 Project Structure

```
llm-rag-data-platform/
├── src/ragplatform/
│   ├── config.py                  # Env-driven settings (pydantic-settings)
│   ├── pipeline.py                # Runs all pipeline steps + run log
│   ├── assistant.py               # LLM router: RAG vs text-to-SQL
│   ├── cli.py                     # `ragp` command-line tool
│   ├── utils.py                   # Logging, hashing, JSONL helpers
│   ├── ingestion/
│   │   ├── generator.py           # Generates messy daily helpdesk exports
│   │   └── bronze.py              # Incremental bronze loader (manifest, permissive parsing)
│   ├── processing/
│   │   ├── pii.py                 # PII redaction (email, phone, card+Luhn, IP, names)
│   │   ├── silver.py              # Typing, CDC dedup, quarantine, redaction
│   │   ├── quality.py             # Data-quality expectations + gate
│   │   └── chunking.py            # Heading-aware recursive chunking
│   ├── llm/
│   │   ├── client.py              # Claude client: effort, caching, fallbacks, cost log
│   │   ├── mock.py                # Offline mock LLM (same interface)
│   │   ├── prompts.py             # Versioned prompts
│   │   └── schemas.py             # Pydantic structured-output schemas
│   ├── enrichment/
│   │   └── tickets.py             # Gold layer: incremental LLM ticket enrichment
│   ├── retrieval/
│   │   ├── embeddings.py          # FastEmbed + hashing fallback
│   │   ├── vector_store.py        # Qdrant wrapper
│   │   ├── hybrid.py              # BM25, Reciprocal Rank Fusion, diversity
│   │   ├── indexer.py             # Builds the knowledge-base index
│   │   ├── rag.py                 # RAG pipeline with citations
│   │   └── text.py                # Tokenizer for BM25
│   ├── analytics/
│   │   ├── warehouse.py           # DuckDB tables and views
│   │   └── text_to_sql.py         # SQL generation, validation, self-correction
│   ├── evaluation/
│   │   └── evaluate.py            # Retrieval metrics + LLM-as-judge
│   ├── api/
│   │   └── main.py                # FastAPI app
│   └── ui/
│       └── app.py                 # Streamlit chat app
├── orchestration/airflow/
│   ├── Dockerfile                 # Airflow 3 image
│   └── dags/llm_rag_platform_dag.py  # TaskFlow DAG
├── sample_data/
│   ├── docs/                      # 9 help-center articles (Markdown)
│   └── eval/golden_qa.jsonl       # 18-question evaluation set
├── tests/                         # 52 offline unit + integration tests
├── docs/
│   ├── ARCHITECTURE.md            # Layers, data flow, failure handling, scaling
│   ├── AI_CONCEPTS.md             # Every AI concept explained with code pointers
│   └── DATA_MODEL.md              # Table schemas and data-quality rules
├── Dockerfile                     # App image (non-root)
├── docker-compose.yml             # Qdrant + pipeline + API + UI (+ Airflow)
├── Makefile                       # Shortcuts (make test, make pipeline, ...)
├── pyproject.toml                 # Package, dependencies, ruff/pytest config
└── .env.example                   # Configuration template
```

---

## 🧩 Component Descriptions

### 1. **Bronze Ingestion** ([bronze.py](src/ragplatform/ingestion/bronze.py))
- Loads only **new or changed** files, tracked in a SHA-256 manifest, so re-runs are safe.
- Keeps every field as a string plus lineage columns (`_source_file`, `_ingested_at`, ...).
- Corrupt JSON lines are **kept** in a `_corrupt_record` column instead of being dropped.

### 2. **Silver Cleaning** ([silver.py](src/ragplatform/processing/silver.py), [pii.py](src/ragplatform/processing/pii.py))
- Parses mixed timestamp formats and maps enum values to a standard set.
- **CDC merge:** keeps the latest version of each ticket.
- Moves rows with no ID, corrupt JSON or impossible dates to **quarantine**.
- **Redacts PII** (emails, phones, card numbers with Luhn check, IPs, secrets, names)
  *before* any LLM or embedding sees the text.

### 3. **Data-Quality Gate** ([quality.py](src/ragplatform/processing/quality.py))
- 21 expectations: unique keys, valid enums, timestamps in order, CSAT range, **no PII left**.
- A failed **critical** check raises `DataQualityError` and stops the pipeline.

### 4. **LLM Enrichment** ([tickets.py](src/ragplatform/enrichment/tickets.py))
- Calls the LLM in parallel threads with a fixed output schema (`TicketEnrichment`).
- Results are **cached** by ticket + content hash + prompt version + model, so a re-run makes
  0 new calls.
- Failed rows go to a **dead-letter** table instead of failing the run.

### 5. **Hybrid RAG** ([hybrid.py](src/ragplatform/retrieval/hybrid.py), [rag.py](src/ragplatform/retrieval/rag.py))
- Knowledge base = help-doc chunks **+** resolved past cases.
- Dense (Qdrant) and keyword (BM25) results are merged with **Reciprocal Rank Fusion**.
- A diversity cap stops past cases from crowding out the official docs.
- The answer must cite sources as `[n]`, or say it doesn't know.

### 6. **Text-to-SQL** ([text_to_sql.py](src/ragplatform/analytics/text_to_sql.py))
- The LLM gets the warehouse schema and writes one `SELECT`.
- sqlglot checks it: only `SELECT`, only allowed tables, no file-reading functions, `LIMIT` added.
- Runs on a **read-only** DuckDB connection with external access disabled.
- On error, the LLM sees the error message and retries once.

### 7. **Assistant / Router** ([assistant.py](src/ragplatform/assistant.py))
- One bounded LLM decision (`docs` or `analytics`), then deterministic code.
  A workflow, not an open-ended agent, so cost and latency stay predictable.

### 8. **Evaluation** ([evaluate.py](src/ragplatform/evaluation/evaluate.py))
- Retrieval: **hit rate@k, MRR@k, recall@k** on a golden question set.
- Generation: **LLM-as-judge** scores faithfulness and correctness from 1 to 5.

---

## 📊 Data Models

LLM outputs are Pydantic models ([schemas.py](src/ragplatform/llm/schemas.py)). Extra fields
are forbidden, so the pipeline always receives exactly this shape.

### TicketEnrichment
```python
class TicketEnrichment(BaseModel):
    category: Literal["billing", "sync", "sharing", "security", "api", "account", "mobile", "other"]
    priority: Literal["low", "medium", "high", "urgent"]
    sentiment: Literal["negative", "neutral", "positive"]
    summary: str              # one sentence, no PII
    error_codes: list[str]    # e.g. ["E2002"]
    churn_risk: bool
```

### RouteDecision
```python
class RouteDecision(BaseModel):
    route: Literal["docs", "analytics"]
    reason: str
```

### SQLQuery
```python
class SQLQuery(BaseModel):
    sql: str           # a single read-only DuckDB SELECT
    explanation: str
```

### JudgeVerdict
```python
class JudgeVerdict(BaseModel):
    faithfulness: int  # 1-5, is every claim supported by the context?
    correctness: int   # 1-5, does it match the reference answer?
    reasoning: str
```

Warehouse tables (`fct_tickets`, `dim_kb_chunks`, `vw_daily_ticket_metrics`,
`vw_category_summary`, `ops_llm_calls`, `ops_pipeline_runs`) are documented in
[docs/DATA_MODEL.md](docs/DATA_MODEL.md).

---

## 📚 Examples

### Example 1: Product question → RAG

```bash
ragp ask "Can I get a refund on my annual plan renewal?"
```

```json
{
  "route": "docs",
  "answer": "Annual plans: you can request a full refund within 14 days of the initial purchase or of an annual renewal. [2] ...",
  "citations": [
    {"index": 1, "doc_id": "TCK-00186", "source_type": "case", "section": "billing"},
    {"index": 2, "doc_id": "plans-and-billing", "source_type": "doc", "section": "Refund policy"}
  ],
  "grounded": true
}
```

### Example 2: Business question → Text-to-SQL

```bash
ragp ask "How many tickets per category?"
```

Generated SQL (validated, then run read-only):

```sql
SELECT category, COUNT(*) AS tickets
FROM fct_tickets
GROUP BY category
ORDER BY tickets DESC
LIMIT 100
```

### Example 3: Unsafe SQL is blocked

```text
DROP TABLE fct_tickets                     -> rejected: only SELECT allowed
SELECT * FROM read_csv('/etc/passwd')      -> rejected: blocked function
SELECT * FROM secret_table                 -> rejected: table not in allow-list
```

### Example 4: LLM cost monitoring

```bash
ragp usage     # tokens, latency and estimated $ per task (enrichment, rag, router, sql, judge)
```

---

## 📈 Results

Offline run on the generated dataset (`ragp generate-data`, seed 42):

| Stage | Result |
|---|---|
| 🥉 Bronze | 289 raw records from 3 daily files (2 corrupt JSON lines kept, not dropped) |
| 🥈 Silver | **241 tickets**: 44 duplicate / CDC versions merged, 4 rows quarantined |
| ✅ Data quality | 21 expectations passed, including "no PII left in redacted text" |
| 🥇 Gold | 241 enriched tickets; 64 doc chunks + 180 resolved-case chunks |

RAG retrieval on the 18-question golden set ([golden_qa.jsonl](sample_data/eval/golden_qa.jsonl)):

| Embeddings | Hit rate@5 | MRR@5 | Recall@5 |
|---|---|---|---|
| `bge-small-en-v1.5` + BM25 (default) | **1.00** | **1.00** | **0.98** |
| Hashing embedder + BM25 (fully offline) | 1.00 | 0.90 | 1.00 |

> The golden set is small and written for this demo corpus, so treat these numbers as a
> regression baseline, not a benchmark.

---

## 🔐 Security Features

✅ **PII redaction before the LLM**: prompts, gold tables, embeddings and the vector DB never
see raw personal data, and a data-quality check enforces it.<br/>
✅ **SQL validation**: AST allow-list (SELECT only, known tables, no file/system functions).<br/>
✅ **Read-only warehouse connection** with external access disabled (defence in depth).<br/>
✅ **Prompt-injection hygiene**: user and document text is wrapped in XML tags and treated as data.<br/>
✅ **Pseudonymised customer IDs**: emails are replaced by a hash.<br/>
✅ **Secrets stay local**: `.env`, `data/` and `.venv/` are git-ignored.<br/>
✅ **Non-root Docker image**.

---

## ⚙ Configuration

All settings live in [config.py](src/ragplatform/config.py) and can be overridden with
environment variables or `.env` ([.env.example](.env.example)).

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `auto` | `anthropic`, `mock`, or `auto` (Claude if a key is set) |
| `ANTHROPIC_API_KEY` | *(empty)* | Claude API key |
| `LLM_MODEL` | `claude-opus-5-5` | Claude model ID |
| `LLM_ENRICHMENT_EFFORT` / `LLM_ANSWER_EFFORT` | `low` / `medium` | Reasoning effort per task |
| `LLM_MAX_CONCURRENCY` | `4` | Parallel enrichment calls |
| `LLM_USE_FALLBACKS` | `true` | Fallback model if a request is declined |
| `EMBEDDING_PROVIDER` | `fastembed` | `fastembed` (bge-small) or `hash` (offline) |
| `QDRANT_URL` | *(empty)* | Empty = embedded Qdrant; set for server mode |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `120` | Chunking (characters) |
| `RAG_TOP_K` / `RAG_CANDIDATE_K` | `5` / `20` | Final passages / candidates per retriever |
| `RAG_MAX_CASE_CHUNKS` | `2` | Max past-case chunks in an answer |
| `RAG_QUERY_REWRITE` / `RAG_RERANK` | `false` | Optional LLM retrieval steps |
| `DATA_DIR` | `data` | Where the lakehouse and warehouse are written |

---

## 🧪 Testing

```bash
# Windows PowerShell: $env:LLM_PROVIDER="mock"; $env:EMBEDDING_PROVIDER="hash"; pytest -q
LLM_PROVIDER=mock EMBEDDING_PROVIDER=hash pytest -q    # 52 tests, ~10 s, no network
ruff check .
```

The tests cover PII redaction, chunking, silver cleaning and CDC, the data-quality gate, RRF
maths, hybrid retrieval, 15 blocked SQL-injection / sandbox-escape patterns, the Claude request
shape, incremental re-runs, end-to-end RAG and SQL routing, evaluation, and the HTTP API.

---

## 🛠 Development

### Adding a new document to the knowledge base
1. Drop a Markdown file into `sample_data/docs/`.
2. Run `ragp run-pipeline`. Only the changed file is re-ingested and the index is rebuilt.

### Changing a prompt
1. Edit it in [prompts.py](src/ragplatform/llm/prompts.py).
2. Bump `ENRICHMENT_PROMPT_VERSION`. The cache key includes the version, so tickets are
   re-enriched automatically.

### Adding a new LLM task
1. Add an output schema in [schemas.py](src/ragplatform/llm/schemas.py).
2. Add the prompt in [prompts.py](src/ragplatform/llm/prompts.py).
3. Add a heuristic in [mock.py](src/ragplatform/llm/mock.py) so it still runs offline.

---

## 🚨 Troubleshooting

### Issue: the embedding model download fails (offline / proxy)
Set `EMBEDDING_PROVIDER=hash` to use the built-in hashing embedder (no download).

### Issue: "Storage folder ... is already accessed by another instance of Qdrant client"
Embedded Qdrant allows one process at a time. Stop `ragp serve` before running CLI commands,
or run a Qdrant server (`docker compose up qdrant`) and set `QDRANT_URL=http://localhost:6333`.

### Issue: `DataQualityError` stops the pipeline
A critical check failed. Open the report in `data/quality/` to see which check, and inspect
`data/quarantine/` for rejected rows.

### Issue: port 8000 is busy
`ragp serve --port 8001`

### Issue: answers look extractive / robotic
You're running the offline mock LLM. Set `ANTHROPIC_API_KEY` in `.env` to use Claude.

---

## 🗺 Roadmap

- [ ] Spark + Delta Lake / Iceberg with `MERGE` for large volumes
- [ ] Streaming ingestion (Kafka / Debezium CDC) instead of daily files
- [ ] Message Batches API for bulk enrichment (about 50% cheaper)
- [ ] Blue/green re-indexing with Qdrant collection aliases
- [ ] NER-based PII detection (e.g. Presidio)
- [ ] OpenTelemetry tracing + Grafana dashboards over `ops_llm_calls`
- [ ] Larger golden set with human-labelled relevance judgments

---

## 📖 Documentation

- 📐 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): layers, data flow, sequence diagrams, failure handling, scaling
- 🧠 [docs/AI_CONCEPTS.md](docs/AI_CONCEPTS.md): every AI concept explained, with pointers to the code
- 🗃 [docs/DATA_MODEL.md](docs/DATA_MODEL.md): table schemas for every layer and the data-quality rules

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/my-feature`)
3. Run `ruff check .` and `pytest` before committing
4. Open a pull request

---

## 📄 License

Released under the [MIT License](LICENSE).

## 👨‍💻 Author

**Mofaizan7960** · [github.com/Mofaizan7960](https://github.com/Mofaizan7960)

⭐ If you found this project useful, consider giving it a star!
