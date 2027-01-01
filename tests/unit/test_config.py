import pytest

from ragbot.config import ConfigError, MissingSecretError, get_secret, load_settings


def test_defaults_load():
    s = load_settings(environ={})
    assert s.chunking.chunk_size == 200 and s.chunking.chunk_overlap == 50
    assert s.store.backend == "chroma"


def test_process_environment_is_ignored_by_default_loading():
    """load_settings() with no explicit environment reads os.environ; the suite must have cleared it."""
    s = load_settings()
    assert s.chunking.chunk_size == 200
    assert s.chunking.chunk_overlap == 50
    assert s.store.collection == "text-corpus"


def test_profile_overlay():
    s = load_settings(profile="openai", environ={})
    assert s.llm.provider == "openai_like"
    assert s.llm.api_key_env == "OPENAI_API_KEY"
    # untouched sections keep defaults
    assert s.chunking.chunk_size == 200


def test_env_override_beats_profile():
    s = load_settings(profile="openai", environ={"RAGBOT__CHUNKING__CHUNK_SIZE": "256", "RAGBOT__CHUNKING__CHUNK_OVERLAP": "10"})
    assert s.chunking.chunk_size == 256 and s.chunking.chunk_overlap == 10


def test_explicit_overrides_beat_env_and_accept_dotted_keys():
    s = load_settings(
        environ={"RAGBOT__CHUNKING__CHUNK_SIZE": "256"},
        overrides={"chunking.chunk_size": 128, "chunking.chunk_overlap": 8, "store": {"collection": "x"}},
    )
    assert s.chunking.chunk_size == 128
    assert s.store.collection == "x"


def test_none_override_is_ignored():
    s = load_settings(environ={}, overrides={"chunking.chunk_size": None})
    assert s.chunking.chunk_size == 200


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(Exception, match="chunk_overlap"):
        load_settings(environ={}, overrides={"chunking.chunk_size": 100, "chunking.chunk_overlap": 100})


def test_unknown_profile():
    with pytest.raises(ConfigError, match="not found"):
        load_settings(profile="nope", environ={})


def test_missing_secret_fails_fast_with_name(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    s = load_settings(profile="openai", environ={})
    with pytest.raises(MissingSecretError, match="OPENAI_API_KEY"):
        s.llm.api_key()
    assert s.llm.api_key(required=False) is None


def test_secret_never_printed(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-supersecret")
    s = load_settings(profile="openai", environ={})
    key = s.llm.api_key()
    assert key.get_secret_value() == "sk-supersecret"
    assert "sk-supersecret" not in repr(key) and "sk-supersecret" not in repr(s)
    assert get_secret(None) is None


def test_unknown_key_rejected():
    with pytest.raises(Exception):
        load_settings(environ={}, overrides={"chunking.bogus": 1})


def test_data_source_options_hold_the_source_specific_keys():
    from ragbot.config import DataSourceConfig

    bare = DataSourceConfig.model_validate({"type": "folder", "name": "x"})
    assert bare.options == {}
    full = DataSourceConfig.model_validate({"type": "folder", "name": "x", "path": "./d", "recursive": False})
    assert full.options == {"path": "./d", "recursive": False}
