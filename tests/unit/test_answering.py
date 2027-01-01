import asyncio
import json

import pytest
from llama_index.core.base.llms.types import ChatMessage, MessageRole, ToolCallBlock
from llama_index.core.llms import MockLLM
from llama_index.core.llms.mock import MockFunctionCallingLLM

from ragbot.answering import AnswerService
from ragbot.config import AgentConfig
from ragbot.retriever import RetrieverService


def scripted(query="dog cat", final="Dogs and cats play together [1]."):
    """Function-calling LLM: first turn calls the tool, second turn answers."""
    def gen(messages, **kwargs):
        if any(m.role == MessageRole.TOOL for m in messages):
            return ChatMessage(role=MessageRole.ASSISTANT, content=final)
        return ChatMessage(role=MessageRole.ASSISTANT, blocks=[
            ToolCallBlock(tool_call_id="t1", tool_name="search_knowledge_base", tool_kwargs={"query": query})])

    return MockFunctionCallingLLM(response_generator=gen)


@pytest.fixture
def retriever(settings, backend, embed, ingestor, tmp_path):
    d = tmp_path / "corpus"
    d.mkdir()
    (d / "fruit.txt").write_text("apple banana cherry apple pie. " * 5)
    (d / "pets.txt").write_text("the dog and the cat play. " * 5)
    ingestor.ingest(str(d), collection="main")
    return RetrieverService(backend, embed, settings.retrieval, settings.embedding, "main")


def svc(llm, retriever, **cfg):
    return AnswerService(llm, retriever, AgentConfig(**cfg))


async def test_agent_calls_tool_and_fills_sources(retriever):
    ans = await svc(scripted(), retriever).ask("what do pets do?", top_k=1)
    assert ans.text.startswith("Dogs and cats")
    assert [c["name"] for c in ans.tool_calls] == ["search_knowledge_base"]
    assert ans.tool_calls[0]["kwargs"] == {"query": "dog cat"}
    assert len(ans.sources) == 1 and ans.sources[0].metadata["file_name"] == "pets.txt"
    json.dumps(ans.to_dict())


async def test_private_content_requires_debug(retriever, caplog):
    service = svc(scripted("dog search-canary", "answer-canary"), retriever)
    with caplog.at_level("INFO"):
        answer = await service.ask("question-canary", top_k=1)
    passage = "the dog and the cat play"
    assert passage in answer.sources[0].text
    assert "question_chars=" in caplog.text
    for marker in ("question-canary", "search-canary", passage, "answer-canary"):
        assert marker not in caplog.text
    with caplog.at_level("DEBUG", logger="ragbot.agent"):
        await service.ask("question-canary", top_k=1)
    assert "question-canary" in caplog.text and passage in caplog.text


async def test_private_source_output(retriever, tmp_path):
    from ragbot.answering.tools import format_chunks
    from ragbot.retriever import RetrievedChunk

    chunk = (await retriever.aretrieve("dog", top_k=1))[0]
    assert chunk.source == "pets.txt"
    assert str(tmp_path) not in json.dumps(chunk.metadata)
    assert str(tmp_path) not in json.dumps(chunk.to_dict())
    assert str(tmp_path) not in format_chunks([chunk])
    assert RetrievedChunk("", None, {"origin": r"C:\private\notes.txt"}).source == "notes.txt"
    assert RetrievedChunk("", None, {"origin": "hf://org/data#1"}).source == "hf://org/data#1"


@pytest.mark.parametrize("mode", ["query", "agent"])
async def test_only_copied_tags_are_removed(retriever, monkeypatch, mode, tmp_path):
    expected = "GET /v1/orders [paid] (source: customer) [1]."
    raw = expected[:-1] + "(source: pets.txt)."
    if mode == "query":
        raw = expected[:-1] + f"(source: {tmp_path / 'corpus' / 'pets.txt'})."

    class Response:
        async def asynthesize(self, *args):
            return self

        async def async_response_gen(self):
            for char in raw:
                yield char

    monkeypatch.setattr("ragbot.answering.service.get_response_synthesizer", lambda **kw: Response())
    service = svc(scripted(final=raw), retriever, mode=mode)
    events = [e async for e in service.stream("dog", top_k=1)]
    assert "".join(e.text for e in events if e.type == "token") == expected
    assert events[-1].answer.text == expected
    assert events[-1].answer.sources[0].source == "pets.txt"


async def test_stream_events_order(retriever):
    evs = [e async for e in svc(scripted(), retriever).stream("q", top_k=1)]
    types = [e.type for e in evs]
    assert types.index("tool_call") < types.index("tool_result") < types.index("done")
    assert "".join(e.text for e in evs if e.type == "token") == "Dogs and cats play together [1]."
    assert evs[-1].answer.sources


async def test_per_call_collection_override(retriever, ingestor, tmp_path):
    d = tmp_path / "o"
    d.mkdir()
    (d / "r.txt").write_text("rocket rocket ocean. ")
    ingestor.ingest(str(d), collection="space")
    ans = await svc(scripted("rocket"), retriever).ask("x", collection="space", top_k=1)
    assert ans.sources[0].collection == "space"


async def test_session_memory_and_lru(retriever):
    s = svc(scripted(), retriever, max_sessions=2)
    await s.ask("a", session_id="s1")
    await s.ask("b", session_id="s2")
    await s.ask("c", session_id="s3")
    assert list(s._sessions) == ["s2", "s3"]
    await s.ask("again", session_id="s2")
    assert len(s._sessions["s2"].get_all()) >= 4  # two turns kept
    s.clear_session("s2")
    assert "s2" not in s._sessions


async def test_query_mode_is_deterministic_and_cites(retriever):
    s = svc(MockLLM(max_tokens=20), retriever, mode="query")
    ans = await s.ask("dog", top_k=1)
    assert ans.mode == "query" and ans.tool_calls == []
    assert ans.sources[0].metadata["file_name"] == "pets.txt" and ans.text


async def test_query_mode_no_results_skips_llm(retriever):
    s = svc(MockLLM(), retriever, mode="query")
    assert (await s.ask("dog", top_k=1)).sources
    r = RetrieverService(retriever.backend, retriever.embed_model, retriever.cfg.model_copy(update={"similarity_cutoff": 2.0}),
                         retriever.embedding_cfg, "main")
    ans = await svc(MockLLM(), r, mode="query").ask("dog")
    assert "couldn't find" in ans.text and ans.sources == []


async def test_agent_type_auto_selection(retriever):
    from llama_index.core.agent.workflow import FunctionAgent, ReActAgent

    assert svc(scripted(), retriever)._agent_class() is FunctionAgent
    assert svc(MockLLM(), retriever)._agent_class() is ReActAgent
    assert svc(scripted(), retriever, type="react")._agent_class() is ReActAgent


def test_ask_sync_plain_and_inside_running_loop(retriever):
    s = svc(scripted(), retriever)
    assert s.ask_sync("q", top_k=1).sources

    async def inside():
        return s.ask_sync("q again", session_id="x", top_k=1)  # sync call from a running loop

    assert asyncio.run(inside()).sources
    assert s.ask_sync("third", session_id="x", top_k=1).text  # reuse memory across calls/loops
