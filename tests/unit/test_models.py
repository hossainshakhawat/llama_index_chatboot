import pytest
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.llms import MockLLM

from ragbot.config import ConfigError, load_settings
from ragbot.models import build_embedding, build_llm
from ragbot.models.base import MissingExtraError, register_embedding, register_llm


def settings(**o):
    return load_settings(environ={}, overrides=o)


def test_ollama_types():
    pytest.importorskip("llama_index.llms.ollama", reason="needs the ollama extra: uv sync --extra ollama")
    pytest.importorskip("llama_index.embeddings.ollama", reason="needs the ollama extra: uv sync --extra ollama")
    from llama_index.embeddings.ollama import OllamaEmbedding
    from llama_index.llms.ollama import Ollama

    s = settings()
    assert isinstance(build_llm(s.llm), Ollama)
    assert isinstance(build_embedding(s.embedding), OllamaEmbedding)


def _need_openai_like():
    reason = "needs the openai-like extra: uv sync --extra openai-like"
    pytest.importorskip("llama_index.llms.openai_like", reason=reason)
    pytest.importorskip("llama_index.embeddings.openai_like", reason=reason)


def _need_hf_api():
    reason = "needs the hf-api extra: uv sync --extra hf-api"
    pytest.importorskip("llama_index.llms.huggingface_api", reason=reason)
    pytest.importorskip("llama_index.embeddings.huggingface_api", reason=reason)


def test_openai_like_types_and_missing_key(monkeypatch):
    _need_openai_like()
    from llama_index.embeddings.openai_like import OpenAILikeEmbedding
    from llama_index.llms.openai_like import OpenAILike

    s = load_settings(profile="openai", environ={})
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        build_llm(s.llm)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    llm = build_llm(s.llm)
    assert isinstance(llm, OpenAILike) and llm.metadata.is_function_calling_model
    assert isinstance(build_embedding(s.embedding), OpenAILikeEmbedding)


def test_openai_like_keyless_local_server():
    _need_openai_like()
    s = settings(llm={"provider": "openai_like", "model": "m", "base_url": "http://localhost:1234/v1"})
    assert build_llm(s.llm) is not None


def test_hf_api_types(monkeypatch):
    _need_hf_api()
    from llama_index.embeddings.huggingface_api import HuggingFaceInferenceAPIEmbedding
    from llama_index.llms.huggingface_api import HuggingFaceInferenceAPI

    monkeypatch.setenv("HF_TOKEN", "hf_x")
    s = load_settings(profile="hf_api", environ={})
    assert isinstance(build_llm(s.llm), HuggingFaceInferenceAPI)
    assert isinstance(build_embedding(s.embedding), HuggingFaceInferenceAPIEmbedding)


def test_hf_local_without_extra_gives_clear_message():
    s = load_settings(profile="hf_local", environ={})
    try:
        build_embedding(s.embedding)
    except MissingExtraError as e:
        assert "uv sync --extra hf-local" in str(e)


def test_unknown_provider():
    s = settings(llm={"provider": "nope", "model": "x"})
    with pytest.raises(ConfigError, match="Unknown llm provider 'nope'"):
        build_llm(s.llm)
    s = settings(embedding={"provider": "nope", "model": "x"})
    with pytest.raises(ConfigError, match="Unknown embedding provider"):
        build_embedding(s.embedding)


def test_llm_and_embedding_independent_and_pluggable():
    register_llm("mock")(lambda cfg: MockLLM())
    register_embedding("mock")(lambda cfg: MockEmbedding(embed_dim=8))
    s = settings(llm={"provider": "mock", "model": "-"}, embedding={"provider": "ollama", "model": "nomic-embed-text"})
    from llama_index.embeddings.ollama import OllamaEmbedding

    assert isinstance(build_llm(s.llm), MockLLM)
    assert isinstance(build_embedding(s.embedding), OllamaEmbedding)
    s2 = settings(llm={"provider": "ollama", "model": "llama3.2"}, embedding={"provider": "mock", "model": "-"})
    assert isinstance(build_embedding(s2.embedding), MockEmbedding)
