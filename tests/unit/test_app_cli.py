from typer.testing import CliRunner

from ragbot.app import RagApp
from ragbot.cli import app as cli


def test_from_config_shorthand_overrides():
    a = RagApp.from_config(collection="abc", chunk_size=200, chunk_overlap=20, top_k=3)
    assert a.settings.store.collection == "abc"
    assert (a.settings.chunking.chunk_size, a.settings.retrieval.top_k) == (200, 3)


def test_cli_sources_inspect_folder_and_errors(tmp_path):
    (tmp_path / "x.txt").write_text("hello")
    r = CliRunner().invoke(cli, ["sources", "inspect", str(tmp_path)])
    assert r.exit_code == 0 and '"files": 1' in r.stdout
    r = CliRunner().invoke(cli, ["sources", "inspect", "nope-not-here"])
    assert r.exit_code == 1
