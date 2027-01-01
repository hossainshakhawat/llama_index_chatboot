from ragbot.ingestion.pipeline import resolve_sources
from ragbot.ingestion.sources import build_loader


def test_skip_external_links(settings, tmp_path, caplog):
    root = tmp_path / "docs"
    root.mkdir()
    (root / "good.txt").write_text("safe")
    outside = tmp_path / "docs-other"
    outside.mkdir()
    secret = outside / "private.txt"
    secret.write_text("outside canary")
    (root / "link.txt").symlink_to(secret)
    (root / "other").symlink_to(outside, target_is_directory=True)
    loader = build_loader(resolve_sources(settings, root)[0])
    assert [doc.text for doc in loader.load()] == ["safe"]
    assert sorted(loader.notes["skipped_links"]) == ["link.txt", "other"]
    assert "outside source" in caplog.text
    info = loader.describe()
    assert info["files"] == 1
    assert info["sample_files"] == ["good.txt"]
    (root / "good.txt").unlink()
    assert list(loader.load()) == []
    assert loader.describe()["files"] == 0
