from __future__ import annotations

from pathlib import Path

from ragbot.config import StoreConfig
from ragbot.store.base import VectorStoreBackend, register_backend, validate_collection_name


class ChromaBackend(VectorStoreBackend):
    def __init__(self, cfg: StoreConfig):
        super().__init__(cfg)
        import chromadb

        Path(cfg.persist_dir).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=cfg.persist_dir)

    def _get(self, collection: str, create: bool = False):
        validate_collection_name(collection)
        if create:
            return self._client.get_or_create_collection(
                collection, configuration={"hnsw": {"space": "cosine"}}
            )
        return self._client.get_collection(collection)

    def get_vector_store(self, collection: str):
        from llama_index.vector_stores.chroma import ChromaVectorStore

        return ChromaVectorStore(chroma_collection=self._get(collection, create=True))

    def list_collections(self) -> list[str]:
        return sorted(getattr(c, "name", c) for c in self._client.list_collections())

    def _drop(self, collection: str) -> None:
        self._client.delete_collection(collection)

    def count(self, collection: str) -> int:
        return self._get(collection).count() if self.exists(collection) else 0

    def get_metadata(self, collection: str) -> dict:
        return dict(self._get(collection).metadata or {})

    def set_metadata(self, collection: str, metadata: dict) -> None:
        col = self._get(collection, create=True)
        merged = {**(col.metadata or {}), **metadata}
        merged.pop("hnsw:space", None)  # immutable index setting; must not be re-sent
        col.modify(metadata=merged)


@register_backend("chroma")
def _build(cfg: StoreConfig) -> VectorStoreBackend:
    return ChromaBackend(cfg)
