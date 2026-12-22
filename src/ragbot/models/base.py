"""Provider registry. A builder takes a config section and returns a llama_index LLM / BaseEmbedding."""

from __future__ import annotations

import importlib
from typing import Callable

from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.llms import LLM

from ragbot.config import ConfigError, EmbeddingConfig, LLMConfig

LLMBuilder = Callable[[LLMConfig], LLM]
EmbeddingBuilder = Callable[[EmbeddingConfig], BaseEmbedding]

_LLMS: dict[str, LLMBuilder] = {}
_EMBEDDINGS: dict[str, EmbeddingBuilder] = {}


class MissingExtraError(ConfigError):
    """An optional dependency group is not installed."""


def register_llm(name: str):
    def deco(fn: LLMBuilder) -> LLMBuilder:
        _LLMS[name] = fn
        return fn

    return deco


def register_embedding(name: str):
    def deco(fn: EmbeddingBuilder) -> EmbeddingBuilder:
        _EMBEDDINGS[name] = fn
        return fn

    return deco


def lazy_import(module: str, attr: str, extra: str):
    """Import lazily so missing extras give an actionable message."""
    try:
        return getattr(importlib.import_module(module), attr)
    except ImportError as e:
        raise MissingExtraError(
            f"{attr} needs the '{extra}' extra: run `uv sync --extra {extra}` ({e})"
        ) from e


def get_llm_builder(provider: str) -> LLMBuilder:
    if provider not in _LLMS:
        raise ConfigError(f"Unknown llm provider {provider!r}. Available: {sorted(_LLMS)}")
    return _LLMS[provider]


def get_embedding_builder(provider: str) -> EmbeddingBuilder:
    if provider not in _EMBEDDINGS:
        raise ConfigError(f"Unknown embedding provider {provider!r}. Available: {sorted(_EMBEDDINGS)}")
    return _EMBEDDINGS[provider]


def llm_providers() -> list[str]:
    return sorted(_LLMS)


def embedding_providers() -> list[str]:
    return sorted(_EMBEDDINGS)
