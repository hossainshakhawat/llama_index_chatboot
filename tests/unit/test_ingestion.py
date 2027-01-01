import pytest

from ragbot.config import ConfigError, DataSourceConfig
from ragbot.ingestion.metadata import coerce_metadata
from ragbot.ingestion.sources import hf_dataset as hf
from ragbot.ingestion.sources.hf_dataset import HFDatasetSource, parse_hf_link
from ragbot.store import IncompatibleCollectionError


# ---------- link parsing
@pytest.mark.parametrize("link,expected", [
    ("https://huggingface.co/datasets/rajpurkar/squad", ("rajpurkar/squad", None, None)),
    ("rajpurkar/squad", ("rajpurkar/squad", None, None)),
    ("squad", ("squad", None, None)),
    ("https://huggingface.co/datasets/squad", ("squad", None, None)),
    ("https://huggingface.co/datasets/org/ds/viewer/sub/test", ("org/ds", "sub", "test")),
    ("https://huggingface.co/datasets/org/ds?config=c&split=validation", ("org/ds", "c", "validation")),
    ("https://huggingface.co/datasets/org/ds?subset=s", ("org/ds", "s", None)),
    ("https://huggingface.co/datasets/org/ds?config=&subset=s", ("org/ds", "s", None)),
    ("https://huggingface.co/datasets/org/ds?config=c&subset=s", ("org/ds", "c", None)),
    ("https://huggingface.co/datasets/org/ds/tree/main", ("org/ds", None, None)),
])
def test_parse_hf_link(link, expected):
    p = parse_hf_link(link)
    assert (p.repo_id, p.subset, p.split) == expected


def test_parse_hf_link_rejects_garbage():
    with pytest.raises(ConfigError):
        parse_hf_link("not a link!!")
    with pytest.raises(ConfigError):
        parse_hf_link("https://huggingface.co/models/org/m")


# ---------- metadata
def test_metadata_coercion():
    m = coerce_metadata({"a": 1, "b": None, "c": ["x", "y"], "d": {"k": 1}, "e": "s" * 5000, "f": True})
    assert "b" not in m and m["a"] == 1 and m["f"] is True
    assert m["c"] == '["x", "y"]' and m["d"] == '{"k": 1}' and len(m["e"]) == 1000


# ---------- HF dataset with injected in-memory data
ROWS = [
    {"id": i, "title": f"T{i}", "question": f"q{i}?", "context": ("apple banana " * 30) + str(i),
     "tags": ["a", "b"]} for i in range(6)
] + [{"id": 99, "title": "dup", "question": "q", "context": ("apple banana " * 30) + "0", "tags": []}]


@pytest.fixture
def fake_hf(monkeypatch):
    calls = []

    def fake(**kw):
        calls.append(kw)
        return iter(ROWS) if kw.get("streaming") else list(ROWS)

    monkeypatch.setattr(hf, "_load_dataset", fake)
    return calls


def src(**kw):
    return HFDatasetSource(DataSourceConfig(type="hf_dataset", name="t", link="org/ds", **kw))


def test_hf_autodetect_picks_longest_string_column(fake_hf):
    s = src(metadata_columns=["title", "tags"], id_column="id")
    docs = list(s.load())
    assert s.notes["text_column"] == "context" and s.notes["text_column_autodetected"]
    assert len(docs) == 7
    assert docs[0].doc_id == "org/ds:-:train:0"
    assert docs[0].metadata["tags"] == '["a", "b"]' and docs[0].metadata["source_name"] == "t"


def test_hf_explicit_template_and_list(fake_hf):
    d = list(src(text_column="{question}\n{title}").load())[0]
    assert d.text == "q0?\nT0"
    d = list(src(text_column=["title", "question"]).load())[0]
    assert d.text == "T0\nq0?"


def test_hf_bad_column_lists_available(fake_hf):
    with pytest.raises(ConfigError) as e:
        list(src(text_column="nope").load())
    assert "Available columns" in str(e.value) and "context" in str(e.value)
    with pytest.raises(ConfigError, match="metadata|unknown column"):
        list(src(text_column="context", metadata_columns=["zzz"]).load())


def test_hf_limit_streams_and_dedupe(fake_hf):
    assert len(list(src(limit=3).load())) == 3
    assert fake_hf[-1]["streaming"] is True
    docs = list(src(dedupe_text=True).load())
    assert len(docs) == 6  # the row duplicating row 0 is skipped


def test_hf_describe(fake_hf):
    d = src().describe()
    assert d["auto_text_column"] == "context"
    assert {c["column"] for c in d["columns"]} >= {"id", "title", "context"}


# ---------- ingestion pipeline
def write(tmp_path, name, text):
    p = tmp_path / "src_docs"
    p.mkdir(exist_ok=True)
    (p / name).write_text(text)
    return p


LONG = " ".join(f"Sentence number {i} talks about apple and banana." for i in range(200))


def test_folder_ingest_and_collections(ingestor, backend, tmp_path):
    a = write(tmp_path, "a.txt", "apple apple pie is tasty. " * 5)
    b = tmp_path / "b"
    b.mkdir()
    (b / "b.txt").write_text("the dog chased the cat. " * 5)
    reports = ingestor.ingest([
        {"type": "folder", "name": "a", "path": str(a), "collection": "fruit"},
        {"type": "folder", "name": "b", "path": str(b), "collection": "pets"},
    ])
    assert {r.collection for r in reports} == {"fruit", "pets"}
    assert backend.count("fruit") >= 1 and backend.count("pets") >= 1
    assert sorted(backend.list_collections()) == ["fruit", "pets"]


def test_collection_arg_overrides_source_collection(ingestor, backend, tmp_path):
    a = write(tmp_path, "a.txt", "apple " * 20)
    ingestor.ingest({"type": "folder", "name": "a", "path": str(a), "collection": "x1"}, collection="forced")
    assert backend.list_collections() == ["forced"]


def test_chunk_size_changes_node_count_and_reset_required(ingestor, backend, tmp_path):
    d = write(tmp_path, "long.txt", LONG)
    r1 = ingestor.ingest(str(d), collection="small", chunk_size=64, chunk_overlap=8)[0]
    r2 = ingestor.ingest(str(d), collection="big", chunk_size=256, chunk_overlap=8)[0]
    assert r1.nodes_added > r2.nodes_added > 0
    with pytest.raises(IncompatibleCollectionError, match="chunk_size"):
        ingestor.ingest(str(d), collection="small", chunk_size=256)
    again = ingestor.ingest(str(d), collection="small", chunk_size=256, chunk_overlap=8, reset=True)[0]
    assert again.nodes_added == r2.nodes_added


def test_reingest_only_embeds_changed_docs(ingestor, backend, tmp_path):
    d = write(tmp_path, "a.txt", "apple " * 50)
    (d / "b.txt").write_text("banana " * 50)
    r1 = ingestor.ingest(str(d), collection="inc")[0]
    assert r1.documents_changed == 2
    total = backend.count("inc")
    r2 = ingestor.ingest(str(d), collection="inc")[0]
    assert r2.nodes_added == 0 and backend.count("inc") == total
    (d / "b.txt").write_text("cherry " * 50)
    r3 = ingestor.ingest(str(d), collection="inc")[0]
    assert r3.documents_changed == 1 and backend.count("inc") == total


def test_embedding_change_blocks_ingest(ingestor, backend, tmp_path, settings, embed):
    from ragbot.ingestion import Ingestor

    d = write(tmp_path, "a.txt", "apple " * 20)
    ingestor.ingest(str(d), collection="emb")
    other = settings.model_copy(deep=True)
    other.embedding.model = "different"
    with pytest.raises(IncompatibleCollectionError, match="embed_model"):
        Ingestor(other, backend, embed).ingest(str(d), collection="emb")


def test_chunk_size_above_embedding_limit_warns(settings, backend, embed, tmp_path):
    from ragbot.ingestion import Ingestor

    s = settings.model_copy(deep=True)
    s.embedding.max_input_tokens = 32
    d = write(tmp_path, "a.txt", "apple " * 20)
    r = Ingestor(s, backend, embed).ingest(str(d), collection="warn", chunk_size=128, chunk_overlap=8)[0]
    assert any("exceeds" in w for w in r.warnings)


def test_long_hf_metadata_does_not_break_splitter(ingestor, fake_hf):
    rows_meta = {"type": "hf_dataset", "name": "m", "link": "org/ds", "text_column": "context",
                 "metadata_columns": ["title", "tags", "question"], "limit": 2}
    r = ingestor.ingest(rows_meta, collection="meta", chunk_size=64, chunk_overlap=8)[0]
    assert r.nodes_added > 0


def test_missing_docstore_for_nonempty_collection_requires_reset(ingestor, backend, tmp_path):
    d = write(tmp_path, "a.txt", "apple " * 20)
    ingestor.ingest(str(d), collection="dstore")
    backend.docstore_path("dstore").unlink()
    with pytest.raises(IncompatibleCollectionError, match="reset=True"):
        ingestor.ingest(str(d), collection="dstore")


def test_unresolvable_source(ingestor):
    with pytest.raises(ConfigError, match="Cannot resolve"):
        ingestor.ingest("definitely-not-here")
