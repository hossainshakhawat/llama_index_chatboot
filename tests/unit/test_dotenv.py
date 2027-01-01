import os
import sys

from ragbot.config import load_settings


def test_only_working_directory_dotenv(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    # Interactive callers make implicit dotenv discovery start in the cwd.
    monkeypatch.setattr(sys, "ps1", ">>> ", raising=False)
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    monkeypatch.setenv("QL_PARENT", "")
    monkeypatch.delenv("QL_PARENT")
    (tmp_path / ".env").write_text("QL_PARENT=outside\n")
    load_settings(environ={})
    assert "QL_PARENT" not in os.environ
    (work / ".env").write_text("QL_PARENT=local\n")
    load_settings(environ={})
    assert os.environ["QL_PARENT"] == "local"
