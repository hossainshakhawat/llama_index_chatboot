# Continuous integration

[ci.yml](../.github/workflows/ci.yml) runs on pull requests and pushes to `main`, with read-only contents access. A newer run cancels the older run on the same ref. No models, running services, `.env` or repository secrets are required.

## Reproduce locally

Use Bash in a clean checkout with uv, Python 3, jq and tar. Installation and builds need network access. Start without `RAGBOT_*` overrides. CI uses copy mode. To check hard-linked ingestion separately, sync a fresh environment with `UV_LINK_MODE=hardlink` and run `pytest tests/unit/test_install.py tests/unit/test_ingestion.py` with its interpreter.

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

# build: warn about known copies (QL-15), but fail on build or archive errors.
uv build --python 3.12
tar -tzf dist/*.tar.gz | awk '/ 2\.py$/ {print "::warning::sdist: " $0}'
python3 -m zipfile -l dist/*.whl | awk '/ 2\.py / {print "::warning::wheel: " $0}'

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

- Three config tests still expect 512/64 instead of 200/50 (QL-14). Non-strict `xfail` reports assertion failures and unexpected passes; other exceptions fail. Remove the marks when defaults are reconciled. Run `.venv/bin/python -m pytest tests/unit/test_config.py --runxfail` to see the failures.
- Coverage measures `ragbot` statements, with a 75% floor against a 76.89% baseline. The duplicate API test still runs twice. No live inference, local HF weights or UI tests: these need services or optional dependencies. No mypy gate until the five existing type errors are resolved (QL-17).

## Require checks (owner)

After the first hosted run, open Settings → Rules → Rulesets. Create or edit an active branch ruleset targeting `main`, enable **Require status checks to pass**, and select `test (3.11)`, `test (3.12)`, `offline-netns`, `lint`, `build` and `secrets-scan` from GitHub Actions. Save the rule. The workflow alone does not block merges.
