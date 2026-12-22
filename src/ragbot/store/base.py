"""Vector store backend interface + registry + compatibility guard."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from llama_index.core.vector_stores.types import BasePydanticVectorStore

from ragbot.config import ConfigError, StoreConfig

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,510}[A-Za-z0-9]$")


class IncompatibleCollectionError(ConfigError):
    """Collection was built with a different embedding model / chunk settings."""


def validate_collection_name(name: str) -> str:
    if not _NAME_RE.match(name):
        raise ConfigError(
            f"Invalid collection name {name!r}: use 3-512 chars of letters, digits, '.', '_' or '-', "
            "starting and ending with a letter or digit."
        )
    return name


@dataclass
class CollectionSignature:
    """What a collection was built with. Stored as collection metadata."""

    embed_provider: str
    embed_model: str
    embed_dim: int | None = None
    chunk_size: int | None = None
    chunk_overlap: int | None = None

    def to_meta(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}


class VectorStoreBackend(ABC):
    """One backend instance serves many named collections."""

    def __init__(self, cfg: StoreConfig):
        self.cfg = cfg

    # --- required
    @abstractmethod
    def get_vector_store(self, collection: str) -> BasePydanticVectorStore: ...

    @abstractmethod
    def list_collections(self) -> list[str]: ...

    @abstractmethod
    def _drop(self, collection: str) -> None: ...

    @abstractmethod
    def count(self, collection: str) -> int: ...

    @abstractmethod
    def get_metadata(self, collection: str) -> dict: ...

    @abstractmethod
    def set_metadata(self, collection: str, metadata: dict) -> None: ...

    # --- shared behaviour
    def exists(self, collection: str) -> bool:
        return collection in self.list_collections()

    def docstore_path(self, collection: str) -> Path:
        return Path(self.cfg.docstore_dir) / f"{collection}.json"

    def delete_collection(self, collection: str) -> None:
        """Remove the vectors AND the collection's docstore (they must not drift apart)."""
        if self.exists(collection):
            self._drop(collection)
        self.docstore_path(collection).unlink(missing_ok=True)

    def check_compatible(self, collection: str, sig: CollectionSignature, *, ingesting: bool) -> None:
        """Raise if the stored signature conflicts with ``sig``.

        Embedding provider/model/dim are always checked (querying and ingesting). Chunk settings are
        only checked when ingesting into a non-empty collection.
        """
        if not self.exists(collection):
            return
        stored = self.get_metadata(collection)
        if not stored.get("embed_model"):
            return  # legacy / empty collection: nothing to compare
        for key in ("embed_provider", "embed_model"):
            if stored.get(key) != getattr(sig, key):
                raise IncompatibleCollectionError(
                    f"Collection {collection!r} was built with {key}={stored.get(key)!r} but the current "
                    f"config uses {getattr(sig, key)!r}. Use a different collection, switch the embedding "
                    f"back, or re-ingest with reset=True."
                )
        if sig.embed_dim and stored.get("embed_dim") and stored["embed_dim"] != sig.embed_dim:
            raise IncompatibleCollectionError(
                f"Collection {collection!r} has embed_dim={stored['embed_dim']} but the current model "
                f"produces {sig.embed_dim}."
            )
        if ingesting and self.count(collection) > 0:
            for key in ("chunk_size", "chunk_overlap"):
                if stored.get(key) is not None and getattr(sig, key) is not None and stored[key] != getattr(sig, key):
                    raise IncompatibleCollectionError(
                        f"Collection {collection!r} has {key}={stored[key]} but ingest uses {getattr(sig, key)}. "
                        f"Use a new collection per chunking experiment, or pass reset=True."
                    )

    def register_signature(self, collection: str, sig: CollectionSignature) -> None:
        self.set_metadata(collection, sig.to_meta())


BackendBuilder = Callable[[StoreConfig], VectorStoreBackend]
_BACKENDS: dict[str, BackendBuilder] = {}


def register_backend(name: str):
    def deco(fn: BackendBuilder) -> BackendBuilder:
        _BACKENDS[name] = fn
        return fn

    return deco


def get_backend_builder(name: str) -> BackendBuilder:
    if name not in _BACKENDS:
        raise ConfigError(f"Unknown store backend {name!r}. Available: {sorted(_BACKENDS)}")
    return _BACKENDS[name]
