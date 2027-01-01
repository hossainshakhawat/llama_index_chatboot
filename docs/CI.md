# Continuous integration

[ci.yml](../.github/workflows/ci.yml) runs on pull requests and pushes to `main`, with read-only contents access. A newer run cancels the older run on the same ref. No models, running services, `.env` or repository secrets are required.

## Reproduce locally

Use Bash in a clean checkout with uv, Python 3, jq and tar. Installation and builds need network access. Start without `RAGBOT_*` overrides. Use a fresh `.venv`: copy mode avoids the NLTK hard-link failure during multi-chunk ingestion (QA QL-01); it doesn't repair a previous install.

```bash
set -eo pipefail
export UV_LINK_MODE=copy PYTHON_DOTENV_DISABLED=1 HF_HUB_OFFLINE=1 ANONYMIZED_TELEMETRY=False

# test (3.11) and test (3.12): locked project + dev group and adapters used by tests.
for py in 3.11 3.12; do
  uv sync --locked --python "$py" --extra api --extra ollama --extra openai-like --extra hf-api
  uv pip install coverage==7.10.7
  .venv/bin/python -m coverage run --source=ragbot -m pytest tests/unit -q -rxX
  .venv/bin/python -m coverage report --precision=2 --fail-under=75
done

# lint: default rules only, no rewrites.
uvx ruff@0.14.10 check src tests

# typecheck (3.11 and 3.12): mypy over src, configured in pyproject.toml, with the same dependencies as the tests.
for py in 3.11 3.12; do
  uv sync --locked --python "$py" --extra api --extra ollama --extra openai-like --extra hf-api
  uv pip install mypy==2.5.0 types-PyYAML==6.0.12.20261230
  .venv/bin/python -m mypy
done

# build: fail on build errors and on copy-suffixed Python files such as "server 2.py",
# "server (1).py" or "server copy.py" among the member names of either archive.
uv build --python 3.12
python3 - <<'PY'
import glob, re, sys, tarfile, zipfile
names = []
for path in glob.glob("dist/*.tar.gz"):
    with tarfile.open(path) as archive:
        names += archive.getnames()
for path in glob.glob("dist/*.whl"):
    with zipfile.ZipFile(path) as archive:
        names += archive.namelist()
stray = re.compile(r" (?:\d+|\(\d+\)|copy(?: \d+)?)\.py$")
bad = sorted(n for n in names if stray.search(n.rsplit("/", 1)[-1]))
if bad:
    print("copy-suffixed Python files in the archives:", bad)
    sys.exit(1)
PY

# secrets-scan: tracked snapshot, not history. Exclude lock hashes and the literal
# environment variable name, not its value. Do not send candidates for verification.
uvx --python 3.12 detect-secrets@1.5.0 scan --no-verify --exclude-files '^uv\.lock$' --exclude-secrets '^OPENAI_API_KEY$' |
  jq -e '.results | if . == {} then true else error("Review secret scan: \(keys)") end'
```

`offline-netns` requires Linux, sudo, util-linux and iproute2. It installs first, then drops privileges and checks that the new namespace has only loopback before running tests. Failure to isolate fails the job.

```bash
uv sync --locked --python 3.12 --extra api --extra ollama --extra openai-like --extra hf-api
sudo unshare -n -- setpriv --reuid="$(id -u)" --regid="$(id -g)" --init-groups \
  env HOME="$HOME" bash -eo pipefail -c '
    ip -j link show | jq -e "map(.ifname) == [\"lo\"]"
    export PYTHON_DOTENV_DISABLED=1 HF_HUB_OFFLINE=1 ANONYMIZED_TELEMETRY=False
    .venv/bin/python -m pytest tests/unit -q -rxX
  '
```

## Limits and follow-up

- Coverage measures `ragbot` statements, with a 75% floor against a 76.89% baseline. No live inference, local HF weights or UI tests: these need services or optional dependencies.
- mypy checks `src` only (not tests). The `ui` extra is not installed in CI and `datasets` ships no type information, so both are listed under `[[tool.mypy.overrides]]` in `pyproject.toml` and code that calls them is not checked against them.

## Require checks (owner)

After the first hosted run, open Settings → Rules → Rulesets. Create or edit an active branch ruleset targeting `main`, enable **Require status checks to pass**, and select `test (3.11)`, `test (3.12)`, `offline-netns`, `lint`, `typecheck (3.11)`, `typecheck (3.12)`, `build` and `secrets-scan` from GitHub Actions. Save the rule. The workflow alone does not block merges.
