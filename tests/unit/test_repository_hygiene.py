"""Guards against stray file-manager copies such as 'server 2.py' (QL-15)."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHIPPED_AND_TESTED = ("src", "tests")
COPY_SUFFIX = re.compile(r" \d+(\.[^ ]+)?$")


def test_no_copy_suffixed_files_in_package_or_tests():
    strays = [
        str(p.relative_to(ROOT))
        for top in SHIPPED_AND_TESTED
        for p in (ROOT / top).rglob("*")
        if "__pycache__" not in p.parts and COPY_SUFFIX.search(p.name)
    ]
    assert strays == []


def test_python_module_names_are_importable_identifiers():
    bad = [
        str(p.relative_to(ROOT))
        for top in SHIPPED_AND_TESTED
        for p in (ROOT / top).rglob("*.py")
        if "__pycache__" not in p.parts and not p.stem.isidentifier()
    ]
    assert bad == []
