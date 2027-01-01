"""Configuration: default.yaml -> profile overlay -> RAGBOT__* env vars -> explicit overrides.

Secrets are never stored in config. Config only holds the *name* of an env var
(e.g. ``api_key_env: OPENAI_API_KEY``); values are resolved on demand via
:func:`get_secret` and kept as ``SecretStr``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

ENV_PREFIX = "RAGBOT__"
PROFILE_ENV = "RAGBOT_PROFILE"
CONFIG_DIR_ENV = "RAGBOT_CONFIG_DIR"


class ConfigError(ValueError):
    """Invalid or inconsistent configuration."""


class MissingSecretError(ConfigError):
    """A required environment variable is not set."""


def get_secret(env_name: str | None, *, required: bool = True) -> SecretStr | None:
    """Resolve a secret from the environment by variable name."""
    if not env_name:
        return None
    value = os.environ.get(env_name)
    if value:
        return SecretStr(value)
    if required:
        raise MissingSecretError(f"Environment variable {env_name} is not set. Set {env_name} (e.g. in .env).")
    return None


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelConfig(_Model):
    """Shared by llm and embedding sections."""

    provider: str
    model: str
    base_url: str | None = None
    base_url_env: str | None = None
    api_key_env: str | None = None
    token_env: str | None = None  # e.g. HF_TOKEN
    extra: dict[str, Any] = Field(default_factory=dict)

    def resolved_base_url(self) -> str | None:
        if self.base_url_env:
            return os.environ.get(self.base_url_env) or self.base_url
        return self.base_url

    def api_key(self, *, required: bool = True) -> SecretStr | None:
        return get_secret(self.api_key_env, required=required)

    def token(self, *, required: bool = True) -> SecretStr | None:
        return get_secret(self.token_env, required=required)


class LLMConfig(ModelConfig):
    temperature: float = 0.1
    max_tokens: int | None = None
    context_window: int | None = None
    is_chat_model: bool = True
    is_function_calling_model: bool = False
    request_timeout: float = 120.0


class EmbeddingConfig(ModelConfig):
    batch_size: int = 32
    max_input_tokens: int | None = None


class ChunkingConfig(_Model):
    chunk_size: int = 512  # tokens
    chunk_overlap: int = 64
    splitter: Literal["sentence"] = "sentence"

    @model_validator(mode="after")
    def _check(self) -> "ChunkingConfig":
        if self.chunk_size <= 0:
            raise ConfigError("chunking.chunk_size must be > 0")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ConfigError("chunking.chunk_overlap must be >= 0 and < chunk_size")
        return self


class StoreConfig(_Model):
    backend: str = "chroma"
    persist_dir: str = "./storage/chroma"
    docstore_dir: str = "./storage/docstore"
    collection: str = "default"


class DataSourceConfig(BaseModel):
    """A typed data source. Extra keys are source-specific (see ingestion/sources)."""

    model_config = ConfigDict(extra="allow")

    type: str
    name: str
    collection: str | None = None

    @property
    def options(self) -> dict[str, Any]:
        """Source-specific keys (path, link, split, ...); empty when there are none."""
        return self.model_extra or {}


class RetrievalConfig(_Model):
    top_k: int = 5
    similarity_cutoff: float | None = None
    rerank: bool = False          # rerank candidates against the query with the LLM before returning top_k
    rerank_fetch_k: int = 15      # candidates retrieved for reranking (>= top_k)


class AgentConfig(_Model):
    mode: Literal["agent", "query"] = "agent"
    type: Literal["auto", "function", "react"] = "auto"
    max_iterations: int = 8
    system_prompt: str | None = None
    max_sessions: int = 100
    memory_token_limit: int = 4000


class Settings(_Model):
    llm: LLMConfig
    embedding: EmbeddingConfig
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    store: StoreConfig = Field(default_factory=StoreConfig)
    data_sources: list[DataSourceConfig] = Field(default_factory=list)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)

    def source(self, name: str) -> DataSourceConfig:
        for s in self.data_sources:
            if s.name == name:
                return s
        names = [s.name for s in self.data_sources]
        raise ConfigError(f"Unknown data source {name!r}. Configured: {names}")


# ----------------------------------------------------------------- loading


def project_config_dir() -> Path:
    env = os.environ.get(CONFIG_DIR_ENV)
    if env:
        return Path(env)
    cwd = Path.cwd() / "config"
    if cwd.is_dir():
        return cwd
    return Path(__file__).resolve().parents[2] / "config"


def deep_merge(base: dict, overlay: dict) -> dict:
    out = dict(base)
    for k, v in overlay.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _read_yaml(path: Path) -> dict:
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    return yaml.safe_load(path.read_text()) or {}


def _env_overrides(environ: dict[str, str]) -> dict:
    """RAGBOT__CHUNKING__CHUNK_SIZE=512 -> {"chunking": {"chunk_size": 512}}."""
    out: dict = {}
    for key, raw in environ.items():
        if not key.startswith(ENV_PREFIX):
            continue
        parts = [p.lower() for p in key[len(ENV_PREFIX):].split("__") if p]
        if not parts:
            continue
        node = out
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return out


def _expand_dotted(overrides: dict[str, Any]) -> dict:
    """Accept {"chunking.chunk_size": 256} as well as nested dicts."""
    out: dict = {}
    for key, value in overrides.items():
        if value is None:
            continue
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        if isinstance(value, dict) and isinstance(node.get(parts[-1]), dict):
            node[parts[-1]] = deep_merge(node[parts[-1]], value)
        else:
            node[parts[-1]] = value
    return out


def load_settings(
    profile: str | None = None,
    overrides: dict[str, Any] | None = None,
    config_dir: str | Path | None = None,
    environ: dict[str, str] | None = None,
) -> Settings:
    """Build Settings. Precedence (low -> high): default.yaml, profile, env, overrides."""
    load_dotenv(override=False)
    env = dict(os.environ if environ is None else environ)
    cdir = Path(config_dir) if config_dir else project_config_dir()

    data = _read_yaml(cdir / "default.yaml")
    profile = profile or env.get(PROFILE_ENV)
    if profile:
        data = deep_merge(data, _read_yaml(cdir / "profiles" / f"{profile}.yaml"))
    data = deep_merge(data, _env_overrides(env))
    if overrides:
        data = deep_merge(data, _expand_dotted(overrides))
    return Settings.model_validate(data)
