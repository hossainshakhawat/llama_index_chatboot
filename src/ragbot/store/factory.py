from ragbot.config import StoreConfig
from ragbot.store import chroma  # noqa: F401  (register)
from ragbot.store.base import VectorStoreBackend, get_backend_builder


def build_store(cfg: StoreConfig) -> VectorStoreBackend:
    return get_backend_builder(cfg.backend)(cfg)
