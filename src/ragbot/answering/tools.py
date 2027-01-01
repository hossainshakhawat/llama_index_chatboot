from __future__ import annotations

import logging
from typing import Sequence

from llama_index.core.llms import LLM
from llama_index.core.postprocessor import LLMRerank
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
from llama_index.core.tools import FunctionTool

from ragbot.retriever import RetrievedChunk, RetrieverService

log = logging.getLogger("ragbot.agent")

TOOL_NAME = "search_knowledge_base"
TOOL_DESCRIPTION = (
    "Search the knowledge base for passages relevant to a query. Returns numbered passages with their "
    "sources. Use specific, self-contained search queries."
)


def format_chunks(chunks: Sequence[RetrievedChunk], start: int = 1) -> str:
    if not chunks:
        return "No relevant passages found."
    return "\n\n".join(f"[{i}] (source: {c.source or 'unknown'})\n{c.text}" for i, c in enumerate(chunks, start))


async def rerank_chunks(llm: LLM, query: str, chunks: list[RetrievedChunk], top_n: int) -> list[RetrievedChunk]:
    """Reorder ``chunks`` by LLM-judged relevance to ``query`` and keep the best ``top_n``. On any reranker
    failure (e.g. unparsable LLM output) fall back to the original retrieval order."""
    if len(chunks) <= 1:
        log.info("rerank skipped: only %d candidate(s)", len(chunks))
        return chunks[:top_n]
    log.info("rerank start: %d candidates -> top %d | query_chars=%d", len(chunks), top_n, len(query))
    by_id = {c.node_id: c for c in chunks}
    nodes = [NodeWithScore(node=TextNode(text=c.text, id_=c.node_id), score=c.score) for c in chunks]
    try:
        ranked = await LLMRerank(llm=llm, top_n=top_n, choice_batch_size=5).apostprocess_nodes(
            nodes, QueryBundle(query))
    except Exception:
        log.warning("rerank failed; keeping retrieval order")
        return chunks[:top_n]
    out = []
    for n in ranked:
        c = by_id[n.node.node_id]
        c.score = n.score  # reranker relevance replaces the vector similarity
        out.append(c)
    if not out:
        log.warning("rerank returned no nodes; keeping retrieval order")
        return chunks[:top_n]
    log.info("rerank done: kept %d of %d | before=%s | after=%s", len(out), len(chunks),
             [c.node_id[:8] for c in chunks[:top_n]], [f"{c.node_id[:8]}:{c.score}" for c in out])
    return out


def make_search_tool(retriever: RetrieverService, collector: list[RetrievedChunk],
                     collection: str | Sequence[str] | None = None, top_k: int | None = None,
                     reranker_llm: LLM | None = None) -> FunctionTool:
    """The retriever as an agent tool. Every chunk it returns is appended to ``collector`` so the answer's
    sources come from what was actually retrieved, not from parsing the model's text.

    With ``reranker_llm`` set, ``rerank_fetch_k`` candidates are retrieved and reranked against the query."""

    async def search_knowledge_base(query: str) -> str:
        if reranker_llm is None:
            log.info("search (no rerank): query_chars=%d", len(query))
            chunks = await retriever.aretrieve(query, top_k=top_k, collection=collection)
        else:
            k = top_k or retriever.cfg.top_k
            candidates = await retriever.aretrieve(query, top_k=max(k, retriever.cfg.rerank_fetch_k),
                                                   collection=collection)
            chunks = await rerank_chunks(reranker_llm, query, candidates, k)
        start = len(collector) + 1
        collector.extend(chunks)
        return format_chunks(chunks, start=start)

    return FunctionTool.from_defaults(async_fn=search_knowledge_base, name=TOOL_NAME, description=TOOL_DESCRIPTION)
