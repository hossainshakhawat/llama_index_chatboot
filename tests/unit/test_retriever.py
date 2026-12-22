import pytest

from ragbot.app import RagApp
from ragbot.config import ConfigError
from ragbot.ingestion import Ingestor
from ragbot.retriever import RetrieverService
from ragbot.store import IncompatibleCollectionError


@pytest.fixture
def corpus(tmp_path):
    d = tmp_path / "corpus"
    d.mkdir()
    (d / "fruit.txt").write_text("apple banana cherry apple pie. " * 5)
    (d / "pets.txt").write_text("the dog and the cat play. " * 5)
    (d / "tech.txt").write_text("python rocket python ocean. " * 5)
    return d


@pytest.fixture
def retriever(settings, backend, embed, ingestor, corpus):
    ingestor.ingest(str(corpus), collection="main")
    return RetrieverService(backend, embed, settings.retrieval, settings.embedding, "main")


def test_returns_expected_chunk(retriever):
    res = retriever.retrieve("tell me about my dog and cat")
    assert res and res[0].metadata["file_name"] == "pets.txt"
    assert res[0].source.endswith("pets.txt")
    assert res[0].score >= res[-1].score
    res = retriever.retrieve("apple", top_k=1)
    assert len(res) == 1 and res[0].metadata["file_name"] == "fruit.txt" and res[0].collection == "main"


def test_to_dict_is_json_serializable(retriever):
    import json

    json.dumps([c.to_dict() for c in retriever.retrieve("python")])


def test_filters_and_cutoff(retriever):
    res = retriever.retrieve("apple", filters={"file_name": "pets.txt"})
    assert {c.metadata["file_name"] for c in res} == {"pets.txt"}
    assert retriever.retrieve("apple", similarity_cutoff=1.1) == []


def test_multiple_collections_merge(settings, backend, embed, ingestor, tmp_path, retriever):
    d = tmp_path / "other"
    d.mkdir()
    (d / "x.txt").write_text("rocket rocket rocket ocean. ")
    ingestor.ingest(str(d), collection="second")
    res = retriever.retrieve("rocket", top_k=2, collection=["main", "second"])
    assert {c.collection for c in res} <= {"main", "second"} and res[0].collection in {"main", "second"}
    assert len(res) == 2


def test_unknown_collection_lists_available(retriever):
    with pytest.raises(ConfigError, match="Available"):
        retriever.retrieve("x", collection="nope-collection")


def test_embedding_mismatch_on_query(settings, backend, embed, retriever):
    other = settings.model_copy(deep=True)
    other.embedding.model = "different"
    r2 = RetrieverService(backend, embed, other.retrieval, other.embedding, "main")
    with pytest.raises(IncompatibleCollectionError):
        r2.retrieve("apple")


async def test_async(retriever):
    res = await retriever.aretrieve("dog", top_k=1)
    assert res[0].metadata["file_name"] == "pets.txt"
