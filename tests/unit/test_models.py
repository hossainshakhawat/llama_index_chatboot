import importlib
import importlib.util

import pytest
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.llms import MockLLM

from ragbot.config import ConfigError, load_settings
from ragbot.models import build_embedding, build_llm
from ragbot.models.base import MissingExtraError, register_embedding, register_llm


def _need_extra(extra, *modules):
    """Skip only when an optional package is absent; an import error inside an installed one propagates."""
    for name in modules:
        try:
            present = importlib.util.find_spec(name) is not None
        except ModuleNotFoundError:
            present = False
        if not present:
            pytest.skip(f"needs the {extra} extra: uv sync --extra {extra}")
        importlib.import_module(name)


def test_need_extra_skips_only_when_the_package_is_absent(tmp_path, monkeypatch):
    (tmp_path / "ragbot_absent_probe_broken.py").write_text("import ragbot_absent_probe_missing_dependency\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(pytest.skip.Exception):
        _need_extra("x", "ragbot_absent_probe_not_installed")
    with pytest.raises(ModuleNotFoundError, match="ragbot_absent_probe_missing_dependency"):
        _need_extra("x", "ragbot_absent_probe_broken")


def settings(**o):
    return load_settings(environ={}, overrides=o)


def test_ollama_types():
    _need_extra("ollama", "llama_index.llms.ollama", "llama_index.embeddings.ollama")
    from llama_index.embeddings.ollama import OllamaEmbedding
    from llama_index.llms.ollama import Ollama

    s = settings()
    assert isinstance(build_llm(s.llm), Ollama)
    assert isinstance(build_embedding(s.embedding), OllamaEmbedding)


def _need_openai_like():
    _need_extra("openai-like", "llama_index.llms.openai_like", "llama_index.embeddings.openai_like")


def _need_hf_api():
    _need_extra("hf-api", "llama_index.llms.huggingface_api", "llama_index.embeddings.huggingface_api")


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


def test_hf_local_without_extra_gives_clear_message(monkeypatch):
    real_import = importlib.import_module

    def fake_import(name, *args, **kwargs):
        if name.startswith("llama_index.embeddings.huggingface") and not name.endswith("_api"):
            raise ModuleNotFoundError(f"No module named {name!r}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    s = load_settings(profile="hf_local", environ={})
    with pytest.raises(MissingExtraError, match="uv sync --extra hf-local"):
        build_embedding(s.embedding)


def test_unknown_provider():
    s = settings(llm={"provider": "nope", "model": "x"})
    with pytest.raises(ConfigError, match="Unknown llm provider 'nope'"):
        build_llm(s.llm)
    s = settings(embedding={"provider": "nope", "model": "x"})
    with pytest.raises(ConfigError, match="Unknown embedding provider"):
        build_embedding(s.embedding)


def test_llm_and_embedding_independent_and_pluggable():
    _need_extra("ollama", "llama_index.embeddings.ollama")
    register_llm("mock")(lambda cfg: MockLLM())
    register_embedding("mock")(lambda cfg: MockEmbedding(embed_dim=8))
    s = settings(llm={"provider": "mock", "model": "-"}, embedding={"provider": "ollama", "model": "nomic-embed-text"})
    from llama_index.embeddings.ollama import OllamaEmbedding

    assert isinstance(build_llm(s.llm), MockLLM)
    assert isinstance(build_embedding(s.embedding), OllamaEmbedding)
    s2 = settings(llm={"provider": "ollama", "model": "llama3.2"}, embedding={"provider": "mock", "model": "-"})
    assert isinstance(build_embedding(s2.embedding), MockEmbedding)
