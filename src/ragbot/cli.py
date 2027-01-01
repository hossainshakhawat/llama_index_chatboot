"""ragbot CLI. Secrets are never printed."""

from __future__ import annotations

import functools
import json
import logging
import os
from typing import Optional

import typer

from ragbot.app import RagApp
from ragbot.config import ConfigError

app = typer.Typer(no_args_is_help=True, add_completion=False, help="llama_index RAG chatbot")
sources_app = typer.Typer(no_args_is_help=True, help="Inspect data sources")
app.add_typer(sources_app, name="sources")

_state: dict = {}


@app.callback()
def main(
    profile: Optional[str] = typer.Option(None, "--profile", "-p", envvar="RAGBOT_PROFILE", help="config/profiles/<name>.yaml"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    _state["profile"] = profile


def _app(**overrides) -> RagApp:
    try:
        return RagApp.from_config(profile=_state.get("profile"), **overrides)
    except ConfigError as e:
        typer.secho(f"Config error: {e}", fg="red", err=True)
        raise typer.Exit(2)


def _guard(fn):
    @functools.wraps(fn)
    def run(*a, **kw):
        try:
            return fn(*a, **kw)
        except ConfigError as e:
            typer.secho(f"Error: {e}", fg="red", err=True)
            raise typer.Exit(1)

    return run


@app.command()
@_guard
def ingest(
    source: Optional[list[str]] = typer.Option(None, "--source", "-s", help="Path, HF link/repo id, or configured source name (repeatable). Default: all configured."),
    collection: Optional[str] = typer.Option(None, "--collection", "-c"),
    chunk_size: Optional[int] = typer.Option(None, "--chunk-size"),
    chunk_overlap: Optional[int] = typer.Option(None, "--chunk-overlap"),
    reset: bool = typer.Option(False, "--reset", help="Delete the collection first"),
):
    """Ingest data sources into a collection."""
    a = _app()
    for r in a.ingest(source or None, collection, chunk_size, chunk_overlap, reset):
        typer.echo(json.dumps(r.to_dict(), indent=2, default=str))


@sources_app.command("inspect")
@_guard
def sources_inspect(source: str = typer.Argument(..., help="Configured name, path, or HF link")):
    """Show columns, types, sample rows and the auto-detected text column before ingesting."""
    typer.echo(json.dumps(_app().inspect_source(source), indent=2, default=str))


@app.command()
@_guard
def collections():
    """List collections and their chunk counts."""
    for name, n in _app().collections().items():
        typer.echo(f"{name}\t{n}")


@app.command()
@_guard
def reset(collection: str):
    """Delete a collection (vectors and docstore)."""
    _app().reset(collection)
    typer.echo(f"deleted {collection}")


@app.command()
@_guard
def retrieve(
    query: str,
    collection: Optional[list[str]] = typer.Option(None, "--collection", "-c", help="Repeatable"),
    top_k: Optional[int] = typer.Option(None, "--top-k", "-k"),
    cutoff: Optional[float] = typer.Option(None, "--cutoff"),
    as_json: bool = typer.Option(False, "--json"),
):
    """Retrieve chunks only (no LLM)."""
    chunks = _app().retriever.retrieve(query, top_k=top_k, collection=collection or None, similarity_cutoff=cutoff)
    if as_json:
        typer.echo(json.dumps([c.to_dict() for c in chunks], indent=2, default=str))
        return
    for i, c in enumerate(chunks, 1):
        score = "n/a" if c.score is None else f"{c.score:.3f}"
        typer.echo(f"[{i}] score={score} {c.collection} :: {c.source}")
        typer.echo("    " + c.text.replace("\n", " ")[:300])


def _print_answer(ans, show_sources: bool = True):
    typer.echo(ans.text)
    if show_sources and ans.sources:
        typer.echo("\nSources:")
        for i, c in enumerate(ans.sources, 1):
            typer.echo(f"  [{i}] {c.source}  (score={'n/a' if c.score is None else f'{c.score:.3f}'})")


@app.command()
@_guard
def ask(
    question: str,
    collection: Optional[list[str]] = typer.Option(None, "--collection", "-c", help="Repeatable"),
    top_k: Optional[int] = typer.Option(None, "--top-k", "-k"),
    mode: Optional[str] = typer.Option(None, "--mode", "-m", help="agent | query"),
    as_json: bool = typer.Option(False, "--json"),
):
    """Ask one question."""
    ans = _app().answerer.ask_sync(question, collection=collection or None, top_k=top_k, mode=mode)
    typer.echo(json.dumps(ans.to_dict(), indent=2, default=str)) if as_json else _print_answer(ans)


@app.command()
@_guard
def chat(
    collection: Optional[list[str]] = typer.Option(None, "--collection", "-c", help="Repeatable"),
    top_k: Optional[int] = typer.Option(None, "--top-k", "-k"),
    mode: Optional[str] = typer.Option(None, "--mode", "-m", help="agent | query"),
):
    """Interactive chat with memory. Ctrl-D or 'exit' to quit."""
    a = _app().answerer
    typer.echo("Type your question ('exit' to quit).")
    while True:
        try:
            q = typer.prompt("you", prompt_suffix=" > ").strip()
        except (EOFError, typer.Abort):
            break
        if q.lower() in {"exit", "quit"}:
            break
        if q:
            _print_answer(a.ask_sync(q, session_id="cli", collection=collection or None, top_k=top_k, mode=mode))


@app.command()
def ui(
    port: int = typer.Option(8000, "--port"),
    host: str = typer.Option("127.0.0.1", "--host"),
    watch: bool = typer.Option(False, "--watch", help="Auto-reload on code changes"),
):
    """Start the Chainlit chat server (needs: uv sync --extra ui)."""
    import subprocess
    import sys
    from pathlib import Path

    try:
        import chainlit  # noqa: F401
    except ImportError:
        typer.secho("Chainlit is not installed: run `uv sync --extra ui`", fg="red", err=True)
        raise typer.Exit(1)
    target = Path(__file__).parent / "ui" / "chainlit_app.py"
    cmd = [sys.executable, "-m", "chainlit", "run", str(target), "--host", host, "--port", str(port), "--headless"]
    if watch:
        cmd.append("-w")
    raise typer.Exit(subprocess.call(cmd))


@app.command()
def api(
    port: int = typer.Option(8001, "--port"),
    host: str = typer.Option("127.0.0.1", "--host"),
    reload: bool = typer.Option(False, "--reload", help="Auto-reload on code changes"),
):
    """Start the headless HTTP API (POST /ask; needs: uv sync --extra api)."""
    try:
        import uvicorn
        import fastapi  # noqa: F401
    except ImportError:
        typer.secho("FastAPI/uvicorn not installed: run `uv sync --extra api`", fg="red", err=True)
        raise typer.Exit(1)
    lg = logging.getLogger("ragbot")
    if not lg.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S"))
        lg.addHandler(h)
        lg.propagate = False
    lg.setLevel(logging.DEBUG if os.getenv("RAGBOT_LOG_LEVEL", "").upper() == "DEBUG" else logging.INFO)
    if _state.get("profile"):
        os.environ["RAGBOT_PROFILE"] = _state["profile"]
    uvicorn.run("ragbot.api.server:create_app", factory=True, host=host, port=port, reload=reload)
