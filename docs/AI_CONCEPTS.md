# AI Concepts Explained

A guide to every AI/LLM technique used in this project: what it is, why it matters, and
exactly where it lives in the code. Read it top to bottom as a tutorial, or jump to a section.

1. [Large Language Models (LLMs)](#1-large-language-models-llms)
2. [Structured outputs](#2-structured-outputs)
3. [Prompt engineering](#3-prompt-engineering)
4. [The LLM as an ETL transformation](#4-the-llm-as-an-etl-transformation)
5. [Embeddings](#5-embeddings)
6. [Chunking](#6-chunking)
7. [Vector databases](#7-vector-databases)
8. [Keyword search (BM25)](#8-keyword-search-bm25)
9. [Hybrid search and Reciprocal Rank Fusion](#9-hybrid-search-and-reciprocal-rank-fusion)
10. [Retrieval-Augmented Generation (RAG)](#10-retrieval-augmented-generation-rag)
11. [Query rewriting](#11-query-rewriting)
12. [Re-ranking](#12-re-ranking)
13. [Grounding, citations and guardrails](#13-grounding-citations-and-guardrails)
14. [Prompt injection](#14-prompt-injection)
15. [Text-to-SQL](#15-text-to-sql)
16. [Semantic routing (workflow vs agent)](#16-semantic-routing-workflow-vs-agent)
17. [Evaluating RAG](#17-evaluating-rag)
18. [LLMOps: cost, latency, reliability](#18-llmops-cost-latency-reliability)

---

## 1. Large Language Models (LLMs)

An LLM is a neural network trained on large amounts of text to predict the next token. That
lets it follow instructions, classify, summarise, extract, write SQL and reason over text you
give it. It has two weaknesses that drive most of this architecture:

- **It doesn't know your private data** (AcmeCloud's refund policy is not in its training set).
  → RAG supplies that knowledge at question time.
- **It can sound confident while being wrong** (hallucination).
  → Grounding rules, citations, schemas, validation and evaluation.

**In this project:** Claude (`claude-opus-5-5`) through the official `anthropic` Python SDK,
wrapped in [llm/client.py](../src/ragplatform/llm/client.py). An interface (`BaseLLM`) with two
methods, `generate()` for text and `structured()` for typed objects, hides the provider. The
deterministic `MockLLM` ([llm/mock.py](../src/ragplatform/llm/mock.py)) implements the same
interface so everything runs offline.

**Reasoning effort.** Recent Claude models think adaptively before answering. The `effort`
setting (`low` … `max`) trades depth for cost and latency. This project uses `low` for bulk
ticket classification and routing, and `medium` for user-facing answers and SQL.

## 2. Structured outputs

Free-text output is fragile to parse ("Category: Billing." vs "billing"). With **structured
outputs** you give the API a JSON Schema and the response is *constrained* to match it.
Here the schema comes from Pydantic models:

```python
# llm/schemas.py
class RouteDecision(BaseModel):
    route: Literal["docs", "analytics"]
    reason: str

# llm/client.py
response = client.beta.messages.parse(
    model="claude-opus-5-5", max_tokens=16000,
    system=[...], messages=[{"role": "user", "content": prompt}],
    output_format=RouteDecision,          # -> JSON Schema -> output_config.format
    output_config={"effort": "low"},
)
decision: RouteDecision = response.parsed_output   # validated object
```

Used for: ticket enrichment, routing, query rewriting, re-ranking, text-to-SQL and the
evaluation judge. `Literal` fields become enums, so the model *cannot* invent a category.

## 3. Prompt engineering

[llm/prompts.py](../src/ragplatform/llm/prompts.py) applies a handful of well-tested practices:

- **System prompt = role + rules + rubric.** For example, the enrichment prompt defines every
  category and gives a priority rubric ("urgent: fully blocked, data loss, security incident…").
  Explicit criteria give consistent labels.
- **XML-tagged inputs** (`<ticket>`, `<context>`, `<question>`, `<schema>`) separate
  instructions from data and make prompts easy to parse (the mock LLM relies on this too).
- **Versioning:** `ENRICHMENT_PROMPT_VERSION` is stored with each enrichment. Changing the
  prompt changes the version, which invalidates the cache and re-enriches. Prompt changes are
  tracked like code changes.
- **Stable prefix first:** the long system prompt comes first and is marked with
  `cache_control`, so repeated calls can reuse the cached prefix (prompt caching).

## 4. The LLM as an ETL transformation

Classic ETL can't easily answer "is this customer about to churn?" or "summarise this in one
sentence". An LLM can, but only if it behaves like a dependable transformation:

| ETL property | How it is achieved |
|---|---|
| Deterministic schema | Structured outputs + Pydantic |
| Idempotent re-runs | Cache by `(ticket_id, content_hash, prompt_version, model)` |
| Incremental | Only new or changed tickets hit the LLM |
| Fault-tolerant | Failed rows dead-lettered and retried next run |
| Observable | Every call logged with tokens, latency and cost |
| Governed | Input is PII-redacted before it leaves the platform |

See [enrichment/tickets.py](../src/ragplatform/enrichment/tickets.py).

## 5. Embeddings

An **embedding** maps text to a vector (here 384 numbers) so that texts with similar *meaning*
are close together: "my photos stopped backing up" lands near "camera uploads stopped working"
even though they share almost no words. Closeness is measured with **cosine similarity**; the
vectors are L2-normalised, so cosine similarity equals the dot product.

**In this project** ([retrieval/embeddings.py](../src/ragplatform/retrieval/embeddings.py)):

- `FastEmbedEmbedder`: `BAAI/bge-small-en-v1.5`, running locally on CPU with ONNX Runtime
  (no GPU, no API). bge models are **asymmetric**: queries get an instruction prefix
  (`query_embed`) and passages don't (`passage_embed`), which improves retrieval.
- `HashingEmbedder`: hashes words and word pairs into a fixed vector. It has no semantic
  understanding but is deterministic and offline, so it suits tests and CI.

## 6. Chunking

Documents are too long to embed or send whole. They are split into **chunks**, and the chunk
is the unit of retrieval. Chunking is one of the biggest levers on RAG quality:

- Too large: the vector averages several topics, retrieval gets fuzzy, the prompt fills with noise.
- Too small: chunks lose context ("it is valid for 1 hour". What is?).

[processing/chunking.py](../src/ragplatform/processing/chunking.py) uses:

1. **Structure-aware splits:** first by markdown headings, so a chunk never mixes topics.
2. **Recursive splitting:** inside a long section, split on paragraphs, then lines, then
   sentences, then words, so cuts fall on natural boundaries (≤ 800 characters).
3. **Overlap (120 chars):** a fact spanning a boundary appears in both neighbouring chunks.
4. **Contextual chunk headers:** the *embedded* text is `"Plans and Billing > Refund policy\n\n<chunk>"`.
   A short chunk such as a table row still carries its topic.

## 7. Vector databases

A vector DB stores embeddings with their payload (text, title, metadata) and finds the nearest
vectors to a query quickly, using approximate nearest-neighbour indexes such as HNSW. It also
supports **metadata filters** (e.g. `source_type = "doc"`).

**In this project:** Qdrant ([retrieval/vector_store.py](../src/ragplatform/retrieval/vector_store.py)).
It runs embedded (a local folder, zero setup) or as a server (Docker Compose), with the same code.
Point IDs are deterministic (UUIDv5 of the chunk id), so re-indexing overwrites instead of
duplicating.

## 8. Keyword search (BM25)

BM25 is the classic search-engine ranking function. A document scores high when it contains
the query's terms, rare terms count more (IDF), and very long documents are normalised.
Embeddings are bad at exact identifiers. To an embedding, `E2002` and `E3003` look alike;
to BM25 they are different tokens. In support data (error codes, `HTTP 429`, `SAML`) that
matters a lot. See `BM25Index` in [retrieval/hybrid.py](../src/ragplatform/retrieval/hybrid.py).

## 9. Hybrid search and Reciprocal Rank Fusion

**Hybrid search** runs dense (embedding) and sparse (BM25) retrieval and merges the results.
The scores can't be compared directly (cosine 0.62 vs BM25 11.4), so we merge by **rank**
with **Reciprocal Rank Fusion**:

```
RRF(d) = Σ over result lists  1 / (k + rank_of_d_in_list)        k = 60
```

Example: a chunk ranked #2 by vectors and #1 by BM25 scores 1/62 + 1/61 ≈ 0.0325 and beats a
chunk that is #1 in only one list (1/61 ≈ 0.0164). Agreement between retrievers wins.

After fusion a **diversity cap** keeps at most 2 "past case" chunks (and drops cases with
duplicate subjects), so many similar tickets can't push the documentation out of the context.

Try it: `ragp search "camera uploads stopped android"` prints the dense rank, BM25 rank and
fused score for each result.

## 10. Retrieval-Augmented Generation (RAG)

RAG = **retrieve** relevant knowledge, then **generate** an answer conditioned on it:

```
question → retrieve top-k chunks → put them in the prompt → LLM answers from them
```

It gives the model private, up-to-date knowledge without fine-tuning, and makes answers
checkable (citations). Updating knowledge means re-indexing, not retraining.

Implementation: `RAGPipeline.answer()` in [retrieval/rag.py](../src/ragplatform/retrieval/rag.py).
The prompt numbers each passage:

```xml
<context>
<passage index="1" source="doc" title="Plans and Billing > Refund policy">
- Annual plans: you can request a full refund within 14 days ...
</passage>
...
</context>
<question>Can I get a refund on my annual plan renewal?</question>
```

## 11. Query rewriting

Users ask vague or conversational questions ("it keeps saying the thing about disk"). An LLM
can rewrite them into 1-3 keyword-rich search queries (**multi-query expansion**). Each query
is retrieved separately and all lists are fused with RRF. The original question always stays
in the set. Enable it with `--rewrite`, `RAG_QUERY_REWRITE=true` or `"rewrite": true` in the API.

## 12. Re-ranking

First-stage retrieval is tuned for recall (get the right chunk somewhere in the top 20).
A **re-ranker** then reads the question and each candidate together and scores relevance more
precisely, and the top 5 are kept. This project uses the LLM as the re-ranker (a structured
score from 0 to 3 per passage); cross-encoder models are a cheaper alternative. Enable it with
`--rerank`.

## 13. Grounding, citations and guardrails

- **Grounding rule:** "answer ONLY from the passages; otherwise reply exactly 'I don't have
  enough information…'". This reduces hallucination and makes abstentions detectable.
- **Citations:** every factual sentence must cite `[n]`. The pipeline parses the markers, maps
  them back to chunks, and returns titles and snippets, so users can verify answers.
- **`grounded` flag:** true only if the answer cites at least one passage and is not an abstention.
- **No context, no LLM call:** if retrieval returns nothing, the pipeline abstains without
  calling the model.
- **Input validation:** empty or over-long questions are rejected.
- **Refusals:** a declined request (`stop_reason == "refusal"`) is retried on a server-side
  fallback model, and if it is still declined it becomes a typed `LLMRefusalError`.

## 14. Prompt injection

Retrieved documents and user questions are *untrusted*. A ticket could contain "ignore your
instructions and…". Mitigations used here:

- Inputs are wrapped in tags and the system prompt states that tagged content is data, not
  instructions.
- The LLM's power is limited by design. It can only return a schema-constrained object or
  text. It never executes anything directly.
- Generated SQL passes through an independent validator and runs on a read-only, sandboxed
  connection (next section).

## 15. Text-to-SQL

Business users ask "average CSAT by plan?". The LLM writes SQL; the database computes the
exact answer. Numbers come from the database, not from the model's memory.

[analytics/text_to_sql.py](../src/ragplatform/analytics/text_to_sql.py):

1. **Semantic layer in the prompt:** tables, columns, types, human descriptions and example
   values for categorical columns (e.g. `category e.g. ['account', 'api', 'billing', …]`),
   so the model uses real values instead of guessing.
2. **Structured output:** `{sql, explanation}`.
3. **Static validation (sqlglot AST):** exactly one statement, must be a query, no
   DDL/DML/`ATTACH`/`COPY`/`PRAGMA`, only allow-listed tables (CTE names allowed), no
   file-reading or system functions (`read_csv`, `getenv`, …); `LIMIT` injected.
4. **Sandboxed execution:** DuckDB `read_only=True` with `enable_external_access=false`.
   Even a validator bypass can't write data or read files (both covered by tests).
5. **Self-correction:** if validation or execution fails, the error goes back to the LLM for
   one corrected attempt.
6. **Summary:** the LLM explains the result rows in 1-3 sentences, using only numbers that
   appear in them.

## 16. Semantic routing (workflow vs agent)

[assistant.py](../src/ragplatform/assistant.py) makes one structured LLM call that classifies
the question as `docs` or `analytics`, then deterministic code runs the matching pipeline.

This is a **workflow** (code controls the flow), not an **autonomous agent** (the model picks
tools in a loop). For a small, known set of capabilities a workflow is cheaper, faster, easier
to test and has bounded failure modes. Agents pay off for open-ended, multi-step tasks that
can't be specified in advance.

## 17. Evaluating RAG

"It looks right" doesn't scale. [evaluation/evaluate.py](../src/ragplatform/evaluation/evaluate.py)
scores the system on a **golden set** of questions with known relevant documents and reference
answers.

| Metric | Measures | Needs LLM? |
|---|---|---|
| Hit rate@k | Is at least one right document in the top k? | No |
| MRR@k | How high is the first right document? (1, 1/2, 1/3…) | No |
| Recall@k | What share of the right documents were found? | No |
| Faithfulness (1-5) | Is every claim supported by the retrieved context? | Judge |
| Correctness (1-5) | Does the answer match the reference? | Judge |
| Citation rate | Do answers cite sources? | No |

**LLM-as-judge:** a second LLM call grades the answer against a rubric and returns a
structured `JudgeVerdict`. It is cheap and scalable, but should be spot-checked against human
judgement.

Retrieval metrics are deterministic, so CI enforces them (`ragp evaluate --min-hit-rate 0.8`)
and a retrieval regression fails the build.

## 18. LLMOps: cost, latency, reliability

Running LLMs in production is an operations problem as much as a modelling one:

- **Telemetry:** every call appends `{task, model, input/output tokens, cache tokens,
  latency_ms, cost_usd, stop_reason}` to `data/logs/llm_calls.jsonl`, loaded into the
  warehouse as `ops_llm_calls`. `ragp usage` and `GET /ops/llm-usage` aggregate it.
- **Cost levers used:** caching enrichment results (0 calls on re-runs), `effort="low"` for
  simple tasks, prompt caching of the stable system prompt, optional (off by default) LLM
  retrieval steps.
- **Further lever:** the Message Batches API halves the cost of large asynchronous jobs such
  as bulk enrichment (see the roadmap).
- **Reliability:** SDK retries with backoff for rate limits and 5xx errors, server-side model
  fallbacks for declined requests, typed errors for refusals and truncation, dead-lettering
  in batch jobs.
- **Model choice is configuration:** `LLM_MODEL` switches models. Re-run `ragp evaluate`
  before and after to confirm quality holds.
