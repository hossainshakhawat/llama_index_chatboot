"""Chainlit UI: a thin layer over RagApp (no RAG logic here).

Run:  uv run chainlit run src/ragbot/ui/chainlit_app.py     (or: uv run ragbot ui)
Profile / config: RAGBOT_PROFILE and RAGBOT__* env vars, exactly like the CLI.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache

import chainlit as cl
from chainlit.input_widget import MultiSelect

from ragbot.app import RagApp


def _setup_logging() -> None:
    # Agent trace (LLM steps, tool calls, tool results) -> terminal. RAGBOT_LOG_LEVEL=WARNING to silence.
    lg = logging.getLogger("ragbot")
    if not lg.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S"))
        lg.addHandler(h)
        lg.propagate = False
    lg.setLevel(os.environ.get("RAGBOT_LOG_LEVEL", "INFO").upper())


_setup_logging()


@lru_cache(maxsize=1)
def get_app() -> RagApp:
    return RagApp.from_config()


def _label(i: int, chunk) -> str:
    name = os.path.basename(chunk.source) if chunk.source else "unknown"
    score = "" if chunk.score is None else f" ({chunk.score:.2f})"
    return f"{i} · {name}{score}"


def _source_elements(sources) -> list[cl.Text]:
    return [
        cl.Text(
            name=_label(i, c),
            content=f"**Source:** `{c.source}`  \n**Collection:** {c.collection}\n\n---\n\n{c.text}",
            display="side",
        )
        for i, c in enumerate(sources, 1)
    ]


@cl.on_chat_start
async def start():
    app = get_app()
    available = app.backend.list_collections()
    if not available:
        await cl.Message(
            "No collections yet. Ingest some data first, e.g. `uv run ragbot ingest -s data/sample -c sample`, "
            "then reload this page."
        ).send()
        cl.user_session.set("collections", [])
        return
    default = app.settings.store.collection
    initial = [default] if default in available else available[:1]
    settings = await cl.ChatSettings(
        [MultiSelect(id="collections", label="Collections to search", values=available, initial=initial)]
    ).send()
    cl.user_session.set("collections", settings.get("collections") or initial)
    await cl.Message(f"Ready. Searching: **{', '.join(cl.user_session.get('collections'))}**. Ask me anything.").send()


@cl.on_settings_update
async def update(settings):
    cl.user_session.set("collections", settings.get("collections") or [])


@cl.on_message
async def on_message(message: cl.Message):
    collections = cl.user_session.get("collections") or []
    if not collections:
        await cl.Message("Pick at least one collection in the settings panel (gear icon).").send()
        return
    app = get_app()
    out = cl.Message(content="")
    steps: dict[str, cl.Step] = {}
    try:
        async for ev in app.answerer.stream(message.content, session_id=cl.context.session.id, collection=collections):
            if ev.type == "token":
                await out.stream_token(ev.text)
            elif ev.type == "tool_call":
                step = cl.Step(name="Searching knowledge base", type="tool")
                step.input = str((ev.data or {}).get("kwargs", {}).get("query", ""))
                await step.send()
                steps[ev.text] = step
            elif ev.type == "tool_result" and ev.text in steps:
                step = steps[ev.text]
                step.output = (ev.data or {}).get("output", "")
                await step.update()
            elif ev.type == "done" and ev.answer is not None:
                out.elements = _source_elements(ev.answer.sources)
                if out.elements:  # Chainlit turns side elements into links only when their name appears in the text
                    await out.stream_token("\n\n**Sources:** " + " | ".join(e.name for e in out.elements))
        await out.send()
    except Exception as e:  # surface config/connection problems in the chat instead of a silent failure
        await out.remove()
        await cl.Message(f"⚠️ {type(e).__name__}: {e}").send()
