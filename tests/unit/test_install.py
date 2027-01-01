def test_multichunk_ingest_without_stopwords(ingestor, tmp_path, monkeypatch):
    from llama_index.core.utils import globals_helper
    from nltk import corpus

    monkeypatch.setattr(globals_helper, "_punkt_tokenizer", None)

    class Unreadable:
        def words(self, language):
            raise PermissionError("multiply-linked corpus")

    monkeypatch.setattr(corpus, "stopwords", Unreadable())
    doc = tmp_path / "long.txt"
    doc.write_text("An apple grows here. " * 120)
    report = ingestor.ingest(str(doc))[0]
    assert report.total_in_collection == report.nodes_added > 1
