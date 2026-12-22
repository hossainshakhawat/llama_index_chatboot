"""python -m ragbot.evaluation --dataset <hf url> --question-field q --answer-field a [...]"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Optional

import typer

from ragbot.app import RagApp
from ragbot.config import ConfigError
from ragbot.evaluation.dataset import EvalDatasetConfig, load_eval_samples
from ragbot.evaluation.metrics import RESPONSE_METRICS, evaluate

log = logging.getLogger("ragbot.eval.cli")

app = typer.Typer(add_completion=False, help="Evaluate the RAG agent (retrieval + response) with LlamaIndex evaluators")


@app.command()
def run(
    dataset: str = typer.Option(..., "--dataset", "-d", help="HuggingFace dataset URL or repo id"),
    question_field: str = typer.Option("question", help="Column holding the question"),
    answer_field: str = typer.Option("answer", help="Column holding the reference answer"),
    id_field: Optional[str] = typer.Option(None, help="Column with the relevant document's id (as ingested). Default: row index"),
    subset: Optional[str] = typer.Option(None),
    split: Optional[str] = typer.Option(None),
    limit: Optional[int] = typer.Option(20, help="Max rows to evaluate (0 = all)"),
    profile: Optional[str] = typer.Option(None, "--profile", "-p", envvar="RAGBOT_PROFILE", help="App profile under test"),
    judge_profile: Optional[str] = typer.Option(None, help="Profile whose LLM acts as judge (default: the app's LLM)"),
    collection: Optional[str] = typer.Option(None),
    top_k: Optional[int] = typer.Option(None),
    mode: Optional[str] = typer.Option(None, help="agent | query"),
    retrieval: bool = typer.Option(True, "--retrieval/--no-retrieval"),
    response: bool = typer.Option(True, "--response/--no-response"),
    metrics: str = typer.Option(",".join(RESPONSE_METRICS), help="Comma list of response metrics"),
    concurrency: int = typer.Option(2),
    output: Path = typer.Option(Path("eval_report.json"), "--output", "-o"),
    hf_token_env: Optional[str] = typer.Option(None, help="Env var name holding an HF token (private datasets)"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    # Eval progress logs (ragbot.eval*) are always shown at INFO; --verbose adds everything else (agent steps etc.)
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("ragbot.eval").setLevel(logging.INFO)
    import os

    try:
        log.info("Starting evaluation: dataset=%s profile=%s judge_profile=%s mode=%s top_k=%s collection=%s "
                 "retrieval=%s response=%s metrics=%s concurrency=%s limit=%s",
                 dataset, profile, judge_profile, mode, top_k, collection, retrieval, response, metrics, concurrency, limit)
        samples = load_eval_samples(EvalDatasetConfig(
            link=dataset, question_field=question_field, answer_field=answer_field, id_field=id_field,
            subset=subset, split=split, limit=limit or None,
            token=os.environ.get(hf_token_env) if hf_token_env else None,
        ))
        log.info("Building app under test (profile=%s)", profile)
        rag = RagApp.from_config(profile=profile)
        judge = RagApp.from_config(profile=judge_profile).llm if judge_profile else None
        report = asyncio.run(evaluate(
            rag, samples, do_retrieval=retrieval, do_response=response, top_k=top_k, collection=collection,
            mode=mode, judge_llm=judge, concurrency=concurrency,
            response_metrics=[m.strip() for m in metrics.split(",") if m.strip()],
        ))
    except ConfigError as e:
        typer.secho(f"Config error: {e}", fg="red", err=True)
        raise typer.Exit(2)
    log.info("Writing per-sample report to %s", output)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    typer.echo(json.dumps(report["summary"], indent=2))
    typer.echo(f"Per-sample report: {output}")
