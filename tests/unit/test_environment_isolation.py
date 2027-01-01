"""The suite must give the same result whatever the caller has exported (QL-14)."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Tests that read the shared config files; they used to break when these variables were set.
CONFIG_TESTS = [
    "tests/unit/test_config.py",
    "tests/unit/test_retriever.py",
    "tests/unit/test_models.py::test_ollama_types",
]


def test_suite_ignores_ragbot_variables_exported_by_the_caller():
    env = dict(os.environ)
    env.update(
        RAGBOT_PROFILE="no_such_profile",
        RAGBOT_CONFIG_DIR=str(ROOT / "no_such_dir"),
        RAGBOT__CHUNKING__CHUNK_SIZE="7",
        RAGBOT__STORE__COLLECTION="from_caller",
    )
    # The inner run must not collect this module again.
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *CONFIG_TESTS]
    done = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=240)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-1000:]
