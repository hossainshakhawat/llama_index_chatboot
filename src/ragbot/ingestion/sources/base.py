"""SourceLoader interface + registry. Add a source type = one new file + @register_source."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Iterable

from llama_index.core import Document

from ragbot.config import ConfigError, DataSourceConfig


class SourceLoader(ABC):
    def __init__(self, cfg: DataSourceConfig):
        self.cfg = cfg
        self.notes: dict = {}  # filled during load() (e.g. auto-detected column); copied into the report

    @property
    def name(self) -> str:
        return self.cfg.name

    @abstractmethod
    def load(self) -> Iterable[Document]:
        """Yield Documents lazily (never materialise a whole dataset)."""

    @abstractmethod
    def describe(self) -> dict:
        """Cheap summary for `ragbot sources inspect`."""


_SOURCES: dict[str, Callable[[DataSourceConfig], SourceLoader]] = {}


def register_source(*types: str):
    def deco(cls):
        for t in types:
            _SOURCES[t] = cls
        return cls

    return deco


def source_types() -> list[str]:
    return sorted(_SOURCES)


def build_loader(cfg: DataSourceConfig) -> SourceLoader:
    if cfg.type not in _SOURCES:
        raise ConfigError(f"Unknown data source type {cfg.type!r}. Available: {source_types()}")
    return _SOURCES[cfg.type](cfg)
