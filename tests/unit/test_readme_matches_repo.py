"""The README must state what the repository contains (QL-16)."""

import re
import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
README = (ROOT / "README.md").read_text()


def _readme_default(section: str, key: str) -> str:
    """Default column of `key` in the README table under '#### `section`'."""
    block = re.search(rf"^#### `{section}`\n(.*?)(?=^#### |^## )", README, re.S | re.M)
    assert block, f"README has no '#### `{section}`' table"
    row = re.search(rf"^\| `{key}` \| `?([^|`]+)`? \|", block.group(1), re.M)
    assert row, f"README table `{section}` has no row for `{key}`"
    return row.group(1).strip()


def test_readme_defaults_match_default_yaml():
    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text())
    for section, key in [("chunking", "chunk_size"), ("chunking", "chunk_overlap"), ("store", "collection")]:
        assert _readme_default(section, key) == str(cfg[section][key]), f"{section}.{key}"


def test_readme_relative_links_point_to_files_in_the_repository():
    targets = re.findall(r"\]\((?!https?://|#)([^)#]+)(?:#[^)]*)?\)", README)
    missing = sorted({t for t in targets if not (ROOT / t).exists()})
    assert missing == []


def test_chainlit_config_is_tracked_and_disables_file_upload():
    # The README says the composer's file attach is disabled in .chainlit/config.toml.
    path = ROOT / ".chainlit" / "config.toml"
    assert path.is_file()
    features = tomllib.loads(path.read_text())["features"]
    assert features["spontaneous_file_upload"]["enabled"] is False


def test_chainlit_config_is_not_git_ignored():
    patterns = [line.strip() for line in (ROOT / ".gitignore").read_text().splitlines()]
    assert "!.chainlit/config.toml" in patterns
    # a later bare ".chainlit/" would ignore the whole folder again, whatever the exception says
    assert ".chainlit/" not in patterns
