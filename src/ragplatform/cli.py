"""Command-line interface: ``ragp --help``."""

from __future__ import annotations

import json
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from ragplatform.config import get_settings
from ragplatform.utils import setup_logging

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="LLM + RAG data platform: pipeline, RAG, text-to-SQL, evaluation.")
console = Console()


@app.callback()
def _main(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    setup_logging("DEBUG" if verbose else None)


@app.command("generate-data")
def generate_data(
    n_tickets: Annotated[int, typer.Option(help="Number of unique tickets")] = 240,
    batches: Annotated[int, typer.Option(help="Number of daily export files")] = 3,
    seed: Annotated[int, typer.Option(help="Random seed (deterministic output)")] = 42,
) -> None:
    """Generate messy synthetic helpdesk exports into data/landing/tickets."""
    from ragplatform.ingestion.generator import generate_tickets

    summary = generate_tickets(get_settings(), n_tickets=n_tickets, n_batches=batches, seed=seed)
    console.print(f"[green]Generated {summary.records} records "
                  f"({summary.unique_tickets} unique tickets) in {len(summary.files)} files")
    for f in summary.files:
        console.print(f"  {f}")


@app.command("run-pipeline")
def run_pipeline_cmd(
    steps: Annotated[str | None, typer.Option(
        help="Comma-separated subset: ingest,silver,quality,enrich,chunk,index,warehouse")] = None,
) -> None:
    """Run the end-to-end pipeline (or selected steps)."""
    from ragplatform.pipeline import run_pipeline

    run = run_pipeline(get_settings(), steps=steps.split(",") if steps else None)
    table = Table(title=f"Pipeline run {run.run_id} - {run.status}")
    for col in ("step", "status", "seconds", "rows out"):
        table.add_column(col)
    for s in run.steps:
        table.add_row(s.step, s.status, f"{s.duration_s:.2f}", str(s.details.get("rows_out", "")))
    console.print(table)


@app.command()
def ask(
    question: str,
    route: Annotated[str | None, typer.Option(help="Force 'docs' or 'analytics'")] = None,
    rewrite: Annotated[bool, typer.Option(help="LLM query rewriting")] = False,
    rerank: Annotated[bool, typer.Option(help="LLM re-ranking")] = False,
    show_context: Annotated[bool, typer.Option(help="Print retrieved passages")] = False,
) -> None:
    """Ask the assistant (routes to RAG or text-to-SQL)."""
    from ragplatform.assistant import Assistant

    assistant = Assistant(get_settings())
    try:
        out = assistant.ask(question, route=route, rewrite=rewrite, rerank=rerank)
    finally:
        assistant.close()
    d = out["details"]
    console.print(Panel(out["answer"] or "(no answer)",
                        title=f"route={out['route']} ({out['route_reason']})",
                        subtitle=f"{out['latency_ms']} ms"))
    if out["route"] == "analytics":
        console.print(f"[bold]SQL:[/bold] {d.get('sql')}")
        if d.get("rows"):
            table = Table()
            for c in d["columns"]:
                table.add_column(str(c))
            for r in d["rows"][:20]:
                table.add_row(*[str(r[c]) for c in d["columns"]])
            console.print(table)
    else:
        for c in d["citations"]:
            console.print(f"  [{c['index']}] {c['title']} > {c['section']} ({c['source_type']})")
        if show_context:
            for i, r in enumerate(d["retrieved"], 1):
                console.print(Panel(r["text"], title=f"[{i}] {r['title']} > {r['section']}"))


@app.command()
def search(query: str, k: Annotated[int, typer.Option()] = 5) -> None:
    """Hybrid search only (no LLM): shows dense/BM25 ranks and the fused RRF score."""
    from ragplatform.llm.mock import MockLLM
    from ragplatform.retrieval.rag import RAGPipeline

    rag = RAGPipeline.from_settings(get_settings(), llm=MockLLM())
    try:
        hits = rag.retriever.retrieve(query, top_k=k)
    finally:
        rag.close()
    table = Table(title=f"Hybrid search: {query}")
    for col in ("#", "chunk", "section", "rrf", "dense", "ranks"):
        table.add_column(col)
    for i, h in enumerate(hits, 1):
        table.add_row(str(i), h.chunk_id, h.payload["section"][:40], f"{h.score:.4f}",
                      f"{h.dense_score:.3f}" if h.dense_score is not None else "-",
                      json.dumps(h.ranks))
    console.print(table)


@app.command()
def sql(question: str) -> None:
    """Text-to-SQL over the warehouse."""
    from ragplatform.assistant import Assistant

    assistant = Assistant(get_settings())
    result = assistant.sql.run(question)
    console.print(f"[bold]SQL:[/bold] {result.sql}")
    if result.error:
        console.print(f"[red]Error:[/red] {result.error}")
        raise typer.Exit(1)
    table = Table()
    for c in result.columns:
        table.add_column(str(c))
    for r in result.rows[:30]:
        table.add_row(*[str(r[c]) for c in result.columns])
    console.print(table)
    console.print(Panel(result.summary or "", title="Summary"))


@app.command()
def evaluate(
    k: Annotated[int, typer.Option(help="Top-k for retrieval metrics")] = 5,
    judge: Annotated[bool, typer.Option(help="Run LLM-as-judge generation metrics")] = True,
    min_hit_rate: Annotated[float, typer.Option(help="Fail if hit rate is below")] = 0.0,
) -> None:
    """Evaluate retrieval (hit rate, MRR, recall) and answers (LLM-as-judge)."""
    from ragplatform.evaluation.evaluate import run_evaluation

    report = run_evaluation(get_settings(), k=k, judge=judge)
    r = report["retrieval"]
    table = Table(title=f"RAG evaluation ({report['examples']} questions)")
    table.add_column("metric")
    table.add_column("value")
    table.add_row(f"hit_rate@{k}", f"{r['hit_rate']:.3f}")
    table.add_row(f"mrr@{k}", f"{r['mrr']:.3f}")
    table.add_row(f"recall@{k}", f"{r['recall']:.3f}")
    if "generation" in report:
        g = report["generation"]
        table.add_row("faithfulness (1-5)", str(g["faithfulness"]))
        table.add_row("correctness (1-5)", str(g["correctness"]))
        table.add_row("citation_rate", str(g["citation_rate"]))
    console.print(table)
    console.print(f"Report: {report['report_path']}")
    if r["hit_rate"] < min_hit_rate:
        console.print(f"[red]hit_rate {r['hit_rate']:.3f} < required {min_hit_rate:.3f}")
        raise typer.Exit(1)


@app.command()
def usage() -> None:
    """LLM usage and estimated cost by task (from the LLMOps log)."""
    import pandas as pd

    from ragplatform.utils import read_jsonl

    rows = read_jsonl(get_settings().llm_usage_log)
    if not rows:
        console.print("No LLM calls logged yet.")
        return
    df = pd.DataFrame(rows)
    agg = df.groupby(["task", "model"]).agg(
        calls=("task", "size"), input_tokens=("input_tokens", "sum"),
        output_tokens=("output_tokens", "sum"), avg_latency_ms=("latency_ms", "mean"),
        cost_usd=("cost_usd", "sum")).reset_index()
    table = Table(title="LLM usage")
    for col in agg.columns:
        table.add_column(col)
    for row in agg.itertuples(index=False):
        table.add_row(row.task, row.model, str(row.calls), str(row.input_tokens),
                      str(row.output_tokens), f"{row.avg_latency_ms:.0f}", f"${row.cost_usd:.4f}")
    console.print(table)


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000, reload: bool = False) -> None:
    """Start the FastAPI server."""
    import uvicorn

    uvicorn.run("ragplatform.api.main:app", host=host, port=port, reload=reload)


@app.command()
def quickstart() -> None:
    """Generate data, run the full pipeline and ask two sample questions."""
    generate_data(n_tickets=240, batches=3, seed=42)
    run_pipeline_cmd(steps=None)
    ask("Can I get a refund on my annual plan renewal?", route=None, rewrite=False,
        rerank=False, show_context=False)
    ask("How many tickets do we have per category?", route=None, rewrite=False, rerank=False,
        show_context=False)


if __name__ == "__main__":
    app()
