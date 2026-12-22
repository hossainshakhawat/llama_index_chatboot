import subprocess
import sys
import textwrap

import pytest

from ragbot.config import ConfigError, StoreConfig
from ragbot.store import CollectionSignature, IncompatibleCollectionError, build_store


@pytest.fixture
def cfg(tmp_path):
    return StoreConfig(persist_dir=str(tmp_path / "chroma"), docstore_dir=str(tmp_path / "docs"))


SIG = CollectionSignature("ollama", "nomic", 768, 512, 64)


def test_unknown_backend(tmp_path):
    with pytest.raises(ConfigError, match="Unknown store backend"):
        build_store(StoreConfig(backend="nope"))


def test_bad_collection_name(cfg):
    with pytest.raises(ConfigError, match="Invalid collection name"):
        build_store(cfg).get_vector_store("a b")


def test_create_list_count_delete(cfg):
    b = build_store(cfg)
    assert b.list_collections() == [] and b.count("docs") == 0
    b.get_vector_store("docs")
    b.get_vector_store("other")
    assert b.list_collections() == ["docs", "other"]
    b.docstore_path("docs").parent.mkdir(parents=True, exist_ok=True)
    b.docstore_path("docs").write_text("{}")
    b.delete_collection("docs")
    assert b.list_collections() == ["other"] and not b.docstore_path("docs").exists()
    b.delete_collection("docs")  # idempotent


def test_metadata_roundtrip(cfg):
    b = build_store(cfg)
    b.register_signature("docs", SIG)
    assert b.get_metadata("docs")["embed_model"] == "nomic"
    b.set_metadata("docs", {"note": "x"})
    m = b.get_metadata("docs")
    assert m["note"] == "x" and m["chunk_size"] == 512


def test_embedding_mismatch_raises_even_when_querying(cfg):
    b = build_store(cfg)
    b.register_signature("docs", SIG)
    b.check_compatible("docs", SIG, ingesting=False)
    with pytest.raises(IncompatibleCollectionError, match="embed_model"):
        b.check_compatible("docs", CollectionSignature("ollama", "other", 768), ingesting=False)
    with pytest.raises(IncompatibleCollectionError, match="embed_dim"):
        b.check_compatible("docs", CollectionSignature("ollama", "nomic", 384), ingesting=False)


def test_chunk_mismatch_only_for_nonempty_ingest(cfg):
    b = build_store(cfg)
    b.register_signature("docs", SIG)
    other = CollectionSignature("ollama", "nomic", 768, 256, 32)
    b.check_compatible("docs", other, ingesting=True)  # empty collection: fine
    b.check_compatible("docs", other, ingesting=False)  # querying: fine
    from llama_index.core.schema import TextNode

    b.get_vector_store("docs").add([TextNode(text="hi", id_="n1", embedding=[0.1] * 768)])
    assert b.count("docs") == 1
    with pytest.raises(IncompatibleCollectionError, match="chunk_size"):
        b.check_compatible("docs", other, ingesting=True)


def test_persists_across_processes(cfg):
    b = build_store(cfg)
    from llama_index.core.schema import TextNode

    b.register_signature("docs", SIG)
    b.get_vector_store("docs").add([TextNode(text="hi", id_="n1", embedding=[0.1] * 4)])
    code = textwrap.dedent(
        f"""
        from ragbot.config import StoreConfig
        from ragbot.store import build_store
        b = build_store(StoreConfig(persist_dir={cfg.persist_dir!r}, docstore_dir={cfg.docstore_dir!r}))
        print(b.count("docs"), b.get_metadata("docs")["embed_model"])
        """
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.split() == ["1", "nomic"]
