from __future__ import annotations

from typing import Sequence

from llama_index.core.tools import FunctionTool

from ragbot.retriever import RetrievedChunk, RetrieverService

TOOL_NAME = "search_knowledge_base"
TOOL_DESCRIPTION = (
    "Search the knowledge base for passages relevant to a query. Returns numbered passages with their "
    "sources. Use specific, self-contained search queries."
)


def format_chunks(chunks: Sequence[RetrievedChunk], start: int = 1) -> str:
    if not chunks:
        return "No relevant passages found."
    return "\n\n".join(f"[{i}] (source: {c.source or 'unknown'})\n{c.text}" for i, c in enumerate(chunks, start))


def make_search_tool(retriever: RetrieverService, collector: list[RetrievedChunk],
                     collection: str | Sequence[str] | None = None, top_k: int | None = None) -> FunctionTool:
    """The retriever as an agent tool. Every chunk it returns is appended to ``collector`` so the answer's
    sources come from what was actually retrieved, not from parsing the model's text."""

    async def search_knowledge_base(query: str) -> str:
        chunks = await retriever.aretrieve(query, top_k=top_k, collection=collection)
        start = len(collector) + 1
        collector.extend(chunks)
        return format_chunks(chunks, start=start)

    return FunctionTool.from_defaults(async_fn=search_knowledge_base, name=TOOL_NAME, description=TOOL_DESCRIPTION)
