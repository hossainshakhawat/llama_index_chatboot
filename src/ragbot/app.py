"""RagApp: one container wiring config -> models -> store -> services. Components are built lazily."""

from __future__ import annotations

from functools import cached_property
from typing import Any

from ragbot.config import Settings, load_settings


class RagApp:
    def __init__(self, settings: Settings):
        self.settings = settings

    @classmethod
    def from_config(cls, profile: str | None = None, **overrides: Any) -> "RagApp":
        """``overrides`` use dotted keys or nested dicts; the shorthands below map to common ones, e.g.
        ``RagApp.from_config(collection="docs", chunk_size=256, top_k=3)``."""
        shorthand = {
            "collection": "store.collection",
            "chunk_size": "chunking.chunk_size",
            "chunk_overlap": "chunking.chunk_overlap",
            "top_k": "retrieval.top_k",
            "mode": "agent.mode",
        }
        mapped = {shorthand.get(k, k): v for k, v in overrides.items()}
        return cls(load_settings(profile=profile, overrides=mapped))

    @cached_property
    def backend(self):
        from ragbot.store import build_store

        return build_store(self.settings.store)

    @cached_property
    def embed_model(self):
        from ragbot.models import build_embedding

        return build_embedding(self.settings.embedding)

    @cached_property
    def llm(self):
        from ragbot.models import build_llm

        return build_llm(self.settings.llm)

    @cached_property
    def ingestor(self):
        from ragbot.ingestion import Ingestor

        return Ingestor(self.settings, self.backend, self.embed_model)

    @cached_property
    def retriever(self):
        from ragbot.retriever import RetrieverService

        s = self.settings
        return RetrieverService(self.backend, self.embed_model, s.retrieval, s.embedding, s.store.collection)

    @cached_property
    def answerer(self):
        from ragbot.answering import AnswerService

        return AnswerService(self.llm, self.retriever, self.settings.agent)

    def ingest(self, source: Any = None, collection: str | None = None, chunk_size: int | None = None,
               chunk_overlap: int | None = None, reset: bool = False):
        return self.ingestor.ingest(source, collection, chunk_size, chunk_overlap, reset)

    def inspect_source(self, source: Any):
        return self.ingestor.inspect(source)

    def collections(self) -> dict[str, int]:
        return {c: self.backend.count(c) for c in self.backend.list_collections()}

    def reset(self, collection: str) -> None:
        self.backend.delete_collection(collection)
