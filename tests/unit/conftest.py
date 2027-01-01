import os

import pytest
from llama_index.core.embeddings import BaseEmbedding

# Variables the app reads from the environment; a caller may have any of them exported.
_APP_ENV_NAMES = ("OPENAI_API_KEY", "OPENAI_BASE_URL", "HF_TOKEN")


@pytest.fixture(autouse=True)
def _isolated_environment(monkeypatch):
    """Every test starts without the caller's app settings, secrets or .env file."""
    for name in list(os.environ):
        if name.startswith("RAGBOT_") or name in _APP_ENV_NAMES:
            monkeypatch.delenv(name)
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")  # do not load a developer's .env


class KeywordEmbedding(BaseEmbedding):
    """Deterministic bag-of-keywords embedding: no network, retrieval is predictable."""

    VOCAB: list[str] = ["apple", "banana", "cherry", "dog", "cat", "rocket", "ocean", "python"]

    def _vec(self, text: str) -> list[float]:
        t = text.lower()
        v = [float(t.count(w)) for w in self.VOCAB]
        return v if any(v) else [0.01] * len(self.VOCAB)

    def _get_query_embedding(self, query): return self._vec(query)
    def _get_text_embedding(self, text): return self._vec(text)
    async def _aget_query_embedding(self, query): return self._vec(query)


@pytest.fixture
def embed():
    return KeywordEmbedding(embed_batch_size=16)


@pytest.fixture
def settings(tmp_path):
    from ragbot.config import load_settings

    return load_settings(environ={}, overrides={
        "store": {"persist_dir": str(tmp_path / "chroma"), "docstore_dir": str(tmp_path / "docs"), "collection": "main"},
        "embedding": {"provider": "mock", "model": "kw", "max_input_tokens": None},
        "chunking": {"chunk_size": 128, "chunk_overlap": 16},
        "data_sources": [],
    })


@pytest.fixture
def backend(settings):
    from ragbot.store import build_store

    return build_store(settings.store)


@pytest.fixture
def ingestor(settings, backend, embed):
    from ragbot.ingestion import Ingestor

    return Ingestor(settings, backend, embed)
