"""RetrieverService: usable standalone (scripts, tests, notebooks), no LLM required."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from llama_index.core import VectorStoreIndex
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.vector_stores.types import ExactMatchFilter, MetadataFilters

from ragbot.config import ConfigError, EmbeddingConfig, RetrievalConfig
from ragbot.store.base import CollectionSignature, VectorStoreBackend


@dataclass
class RetrievedChunk:
    text: str
    score: float | None
    metadata: dict[str, Any] = field(default_factory=dict)
    node_id: str = ""
    collection: str = ""

    def __post_init__(self) -> None:
        # Change the returned copy only: persisted paths still identify documents.
        # Keep the old tag for exact matching only, outside serialized fields.
        self._original_tag = f"(source: {self.source or 'unknown'})"
        self.metadata = self.metadata.copy()
        for key in ("origin", "file_path", "file_name", "source_name"):
            value = self.metadata.get(key)
            if isinstance(value, str) and not value.startswith(("hf://", "https://", "http://")):
                self.metadata[key] = value.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]

    @property
    def source(self) -> str:
        m = self.metadata
        return str(m.get("origin") or m.get("file_path") or m.get("file_name") or m.get("source_name") or "")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["source"] = self.source
        return d


def _to_filters(filters: dict | MetadataFilters | None) -> MetadataFilters | None:
    if filters is None or isinstance(filters, MetadataFilters):
        return filters
    return MetadataFilters(filters=[ExactMatchFilter(key=k, value=v) for k, v in filters.items()])


class RetrieverService:
    def __init__(self, backend: VectorStoreBackend, embed_model: BaseEmbedding, retrieval: RetrievalConfig,
                 embedding: EmbeddingConfig, default_collection: str):
        self.backend, self.embed_model = backend, embed_model
        self.cfg, self.embedding_cfg, self.default_collection = retrieval, embedding, default_collection
        self._indexes: dict[str, VectorStoreIndex] = {}

    # ---------------------------------------------------------------- internals
    def _index(self, collection: str) -> VectorStoreIndex:
        if collection not in self._indexes:
            if not self.backend.exists(collection):
                raise ConfigError(
                    f"Collection {collection!r} does not exist. Available: {self.backend.list_collections()}. "
                    f"Run `ragbot ingest` first."
                )
            sig = CollectionSignature(self.embedding_cfg.provider, self.embedding_cfg.model)
            self.backend.check_compatible(collection, sig, ingesting=False)
            self._indexes[collection] = VectorStoreIndex.from_vector_store(
                self.backend.get_vector_store(collection), embed_model=self.embed_model
            )
        return self._indexes[collection]

    def _targets(self, collection: str | Sequence[str] | None) -> list[str]:
        if collection is None:
            return [self.default_collection]
        return [collection] if isinstance(collection, str) else list(collection)

    def _finish(self, per_collection: list[tuple[str, list]], top_k: int, cutoff: float | None) -> list[RetrievedChunk]:
        chunks = [
            RetrievedChunk(n.node.get_content(), n.score, dict(n.node.metadata), n.node.node_id, col)
            for col, nodes in per_collection for n in nodes
        ]
        if cutoff is not None:
            chunks = [c for c in chunks if c.score is not None and c.score >= cutoff]
        chunks.sort(key=lambda c: c.score if c.score is not None else float("-inf"), reverse=True)
        return chunks[:top_k]

    # ---------------------------------------------------------------- public
    def retrieve(self, query: str, top_k: int | None = None, filters: dict | MetadataFilters | None = None,
                 collection: str | Sequence[str] | None = None, similarity_cutoff: float | None = None
                 ) -> list[RetrievedChunk]:
        k = top_k or self.cfg.top_k
        cutoff = self.cfg.similarity_cutoff if similarity_cutoff is None else similarity_cutoff
        mf = _to_filters(filters)
        out = []
        for col in self._targets(collection):
            r = self._index(col).as_retriever(similarity_top_k=k, filters=mf)
            out.append((col, r.retrieve(query)))
        return self._finish(out, k, cutoff)

    async def aretrieve(self, query: str, top_k: int | None = None, filters: dict | MetadataFilters | None = None,
                        collection: str | Sequence[str] | None = None, similarity_cutoff: float | None = None
                        ) -> list[RetrievedChunk]:
        k = top_k or self.cfg.top_k
        cutoff = self.cfg.similarity_cutoff if similarity_cutoff is None else similarity_cutoff
        mf = _to_filters(filters)
        out = []
        for col in self._targets(collection):
            r = self._index(col).as_retriever(similarity_top_k=k, filters=mf)
            out.append((col, await r.aretrieve(query)))
        return self._finish(out, k, cutoff)
