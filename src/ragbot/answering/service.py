"""AnswerService: agent (retriever as a tool) or deterministic plain-RAG query mode."""

from __future__ import annotations

import asyncio
import logging
import threading
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from typing import Any, AsyncIterator, Coroutine, Literal, Sequence, cast

from llama_index.core.agent.workflow import AgentOutput, AgentStream, FunctionAgent, ReActAgent, ToolCall, ToolCallResult
from llama_index.core.base.response.schema import AsyncStreamingResponse
from llama_index.core.llms import LLM
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.prompts import PromptTemplate
from llama_index.core.response_synthesizers import ResponseMode, get_response_synthesizer
from llama_index.core.schema import NodeWithScore, TextNode

from ragbot.answering.prompts import DEFAULT_SYSTEM_PROMPT, NOT_FOUND, QUERY_MODE_TEMPLATE
from ragbot.answering.tools import make_search_tool
from ragbot.config import AgentConfig
from ragbot.retriever import RetrievedChunk, RetrieverService

log = logging.getLogger("ragbot.agent")

Mode = Literal["agent", "query"]


@dataclass
class Answer:
    text: str
    sources: list[RetrievedChunk] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    mode: str = "agent"
    session_id: str | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["sources"] = [c.to_dict() for c in self.sources]
        return d


@dataclass
class StreamEvent:
    """type: token | tool_call | tool_result | done. ``answer`` is set on done."""

    type: str
    text: str = ""
    data: dict | None = None
    answer: Answer | None = None


class _BackgroundLoop:
    """One persistent event loop in a daemon thread. Sync wrappers run coroutines here, so async clients
    (httpx under the Ollama/OpenAI SDKs) keep a single loop across calls, and it also works when the
    caller already has a running loop (Jupyter)."""

    _lock = threading.Lock()
    _loop: asyncio.AbstractEventLoop | None = None

    @classmethod
    def run(cls, coro: Coroutine) -> Any:
        with cls._lock:
            if cls._loop is None or cls._loop.is_closed():
                loop = asyncio.new_event_loop()
                threading.Thread(target=loop.run_forever, name="ragbot-loop", daemon=True).start()
                cls._loop = loop
        return asyncio.run_coroutine_threadsafe(coro, cls._loop).result()


class AnswerService:
    def __init__(self, llm: LLM, retriever: RetrieverService, cfg: AgentConfig):
        self.llm, self.retriever, self.cfg = llm, retriever, cfg
        self._sessions: OrderedDict[str, ChatMemoryBuffer] = OrderedDict()

    # ------------------------------------------------------------ memory
    def _memory(self, session_id: str | None) -> ChatMemoryBuffer:
        if session_id is None:
            return ChatMemoryBuffer.from_defaults(token_limit=self.cfg.memory_token_limit)
        if session_id in self._sessions:
            self._sessions.move_to_end(session_id)
        else:
            self._sessions[session_id] = ChatMemoryBuffer.from_defaults(token_limit=self.cfg.memory_token_limit)
            while len(self._sessions) > self.cfg.max_sessions:
                self._sessions.popitem(last=False)
        return self._sessions[session_id]

    def clear_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    # ------------------------------------------------------------ agent
    def _agent_class(self):
        if self.cfg.type == "function":
            return FunctionAgent
        if self.cfg.type == "react":
            return ReActAgent
        return FunctionAgent if self.llm.metadata.is_function_calling_model else ReActAgent

    def _reranker_llm(self):
        return self.llm if self.retriever.cfg.rerank else None

    def _build_agent(self, collector, collection, top_k):
        cls = self._agent_class()
        return cls(
            tools=[make_search_tool(self.retriever, collector, collection, top_k, self._reranker_llm())],
            llm=self.llm,
            system_prompt=self.cfg.system_prompt or DEFAULT_SYSTEM_PROMPT,
        )

    # ------------------------------------------------------------ public async API
    async def stream(self, question: str, session_id: str | None = None, collection: str | Sequence[str] | None = None,
                     top_k: int | None = None, mode: Mode | None = None) -> AsyncIterator[StreamEvent]:
        mode = mode or self.cfg.mode
        gen = self._stream_agent if mode == "agent" else self._stream_query
        async for ev in gen(question, session_id, collection, top_k):
            yield ev

    async def ask(self, question: str, session_id: str | None = None, collection: str | Sequence[str] | None = None,
                  top_k: int | None = None, mode: Mode | None = None) -> Answer:
        answer: Answer | None = None
        async for ev in self.stream(question, session_id, collection, top_k, mode):
            if ev.type == "done":
                answer = ev.answer
        assert answer is not None
        return answer

    def ask_sync(self, question: str, session_id: str | None = None, collection: str | Sequence[str] | None = None,
                 top_k: int | None = None, mode: Mode | None = None) -> Answer:
        """Blocking wrapper for scripts/notebooks (safe inside a running event loop)."""
        return _BackgroundLoop.run(self.ask(question, session_id, collection, top_k, mode))

    # ------------------------------------------------------------ agent mode
    async def _stream_agent(self, question, session_id, collection, top_k) -> AsyncIterator[StreamEvent]:
        collector: list[RetrievedChunk] = []
        tool_calls: list[dict] = []
        log.info("question=%r collection=%s", question, collection)
        agent = self._build_agent(collector, collection, top_k)
        # ReAct streams its raw "Thought/Action" text, which must not reach the user: emit only the final answer.
        live_tokens = not isinstance(agent, ReActAgent)
        handler = agent.run(user_msg=question, memory=self._memory(session_id), max_iterations=self.cfg.max_iterations)
        async for ev in handler.stream_events():
            if isinstance(ev, AgentStream) and ev.delta and live_tokens:
                yield StreamEvent("token", ev.delta)
            elif isinstance(ev, AgentOutput):
                # one per LLM step: for ReAct this holds the raw Thought/Action text
                log.info("LLM step: %s | planned tool calls: %s", (ev.response.content or "").strip()[:1500],
                         [(t.tool_name, t.tool_kwargs) for t in ev.tool_calls])
            elif isinstance(ev, ToolCall):
                log.info("TOOL CALL %s %s", ev.tool_name, ev.tool_kwargs)
                tool_calls.append({"name": ev.tool_name, "kwargs": ev.tool_kwargs})
                yield StreamEvent("tool_call", ev.tool_name, {"kwargs": ev.tool_kwargs})
            elif isinstance(ev, ToolCallResult):
                log.info("TOOL RESULT %s:\n%s", ev.tool_name, str(ev.tool_output)[:2000])
                yield StreamEvent("tool_result", ev.tool_name, {"output": str(ev.tool_output)[:2000]})
        result = await handler
        text = (result.response.content or "").strip()
        log.info("FINAL ANSWER: %s", text[:1500])
        if not live_tokens and text:
            yield StreamEvent("token", text)
        yield StreamEvent("done", answer=Answer(text, _dedupe(collector), tool_calls, "agent", session_id))

    # ------------------------------------------------------------ query mode
    async def _stream_query(self, question, session_id, collection, top_k) -> AsyncIterator[StreamEvent]:
        chunks = await self.retriever.aretrieve(question, top_k=top_k, collection=collection)
        if not chunks:
            yield StreamEvent("token", NOT_FOUND)
            yield StreamEvent("done", answer=Answer(NOT_FOUND, [], [], "query", session_id))
            return
        nodes = [
            NodeWithScore(node=TextNode(text=f"[{i}] (source: {c.source or 'unknown'})\n{c.text}", id_=c.node_id), score=c.score)
            for i, c in enumerate(chunks, 1)
        ]
        synth = get_response_synthesizer(
            llm=self.llm, response_mode=ResponseMode.COMPACT, streaming=True,
            text_qa_template=PromptTemplate(QUERY_MODE_TEMPLATE),
        )
        resp = cast(AsyncStreamingResponse, await synth.asynthesize(question, nodes))  # streaming=True above
        parts: list[str] = []
        async for tok in resp.async_response_gen():
            parts.append(tok)
            yield StreamEvent("token", tok)
        yield StreamEvent("done", answer=Answer("".join(parts).strip(), chunks, [], "query", session_id))


def _dedupe(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    seen, out = set(), []
    for c in chunks:
        if c.node_id not in seen:
            seen.add(c.node_id)
            out.append(c)
    return out
