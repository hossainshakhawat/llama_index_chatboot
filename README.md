# ragbot: llama_index RAG agent chatbot

Modular RAG chatbot: persistent local vector store (Chroma), pluggable models (Ollama, HuggingFace, any
OpenAI-compatible endpoint), pluggable data sources (folders, files, HuggingFace datasets), and a
llama_index agent that uses the retriever as a tool. Retriever and answering are plain Python modules you can
call from any script or notebook; the Chainlit UI is only a thin layer on top.

## Contents
1. [Quick start](#quick-start)
2. [How it works: what each part does](#how-it-works-what-each-part-does)
3. [Running each part](#running-each-part)
4. [Configuration](#configuration)
5. [Environment variables](#environment-variables)
6. [Things worth knowing](#things-worth-knowing)
7. [Tests](#tests)

## Quick start
```bash
uv sync --extra ollama                 # pick extras: ollama | openai-like | hf-api | hf-local | ui
cp .env.example .env                   # API keys live ONLY in env vars; config holds just their names
ollama pull llama3.2 && ollama pull nomic-embed-text

uv run ragbot ingest -s data/sample -c sample    # 1. build the index
uv run ragbot ask "How many moons does Mars have?" -c sample   # 2. ask
uv run ragbot ui                                  # 3. or chat in the browser (needs --extra ui)
```

Install extras (combine as needed, e.g. `uv sync --extra ollama --extra ui`):

| Extra | Installs | Use for |
|---|---|---|
| `ollama` | llama-index Ollama LLM + embeddings | local models via Ollama (default) |
| `openai-like` | OpenAILike LLM + embeddings | OpenAI, Groq, OpenRouter, vLLM, LM Studio... |
| `hf-api` | HuggingFace Inference API LLM + embeddings | hosted HF models (needs `HF_TOKEN`) |
| `hf-local` | transformers / sentence-transformers | fully local HF models |
| `ui` | Chainlit | the browser chat UI |

## How it works: what each part does

```
 data sources ──► ingestion ──► embeddings ──► vector store (Chroma, on disk)
 (folder/file/HF)  chunk text    (embedding      │
                                  model)         ▼
 question ──► answering ──► retriever ──► top-k chunks ──► LLM ──► answer + sources
              (agent or     (search the
               plain RAG)    collections)
```

| Part | Code | What it does |
|---|---|---|
| Config | [src/ragbot/config.py](src/ragbot/config.py) | Loads `default.yaml` → profile → env vars → call overrides into a validated `Settings`. Resolves secrets from env var names. |
| App container | [src/ragbot/app.py](src/ragbot/app.py) | `RagApp` wires config → models → store → services lazily. Entry point for Python use. |
| Models | [src/ragbot/models/](src/ragbot/models/) | Builds the LLM and embedding model for a `provider` (`ollama`, `huggingface`, `huggingface_api`, `openai_like`). LLM and embedding providers are independent. |
| Data sources | [src/ragbot/ingestion/sources/](src/ragbot/ingestion/sources/) | Load documents from `folder` / `file` (txt, md, pdf, ... via llama_index readers) or `hf_dataset` (HuggingFace datasets, with text-column auto-detection). |
| Ingestion | [src/ragbot/ingestion/pipeline.py](src/ragbot/ingestion/pipeline.py) | Splits documents into token-sized chunks, embeds them, writes to the store. Incremental: unchanged documents are skipped on re-ingest. |
| Store | [src/ragbot/store/](src/ragbot/store/) | Persistent Chroma collections plus a docstore. Records each collection's embedding model and chunk settings and refuses incompatible mixes. |
| Retriever | [src/ragbot/retriever/](src/ragbot/retriever/) | Embeds the query and returns the top-k chunks (optionally across several collections, with a similarity cutoff). No LLM needed. |
| Answering | [src/ragbot/answering/](src/ragbot/answering/) | `agent` mode: an LLM agent calls the retriever as a search tool, with per-session memory. `query` mode: fixed retrieve-then-answer RAG. Returns text + sources + tool calls. |
| CLI | [src/ragbot/cli.py](src/ragbot/cli.py) | `ragbot` command (Typer) over all of the above. |
| UI | [src/ragbot/ui/chainlit_app.py](src/ragbot/ui/chainlit_app.py) | Chainlit chat: streams tokens, shows search steps and clickable source passages. Contains no RAG logic. |

Typical flow: **ingest once** (CLI/Python) → **retrieve/ask/chat/ui** as often as you like. Ingest and query are
separate steps; the index persists in `./storage/`.

## Running each part

### Ingest: build or update an index
```bash
uv run ragbot sources inspect rajpurkar/squad          # preview columns, types, samples, auto-detected text column
uv run ragbot ingest                                   # all data_sources from config
uv run ragbot ingest -s sample -c docs                 # a configured source name -> collection "docs"
uv run ragbot ingest -s data/sample -c docs --chunk-size 512 --chunk-overlap 64   # a path (repeat -s for more)
uv run ragbot ingest -s https://huggingface.co/datasets/rajpurkar/squad -c squad  # HF dataset link
uv run ragbot ingest -s data/sample -c docs --reset    # wipe the collection first (needed after changing embedding/chunk settings)
```
Prints a JSON report (documents loaded/changed, chunks added, warnings). Re-running only embeds new or changed documents.

### Retrieve: search only, no LLM
```bash
uv run ragbot retrieve "question" -c docs -k 5
uv run ragbot retrieve "question" -c docs -c squad --cutoff 0.4 --json   # several collections, JSON output
```

### Ask / chat: answers
```bash
uv run ragbot ask "question" -c docs                   # one-shot, agent mode (default)
uv run ragbot ask "question" -c docs -m query          # plain retrieve-then-answer RAG
uv run ragbot ask "question" -c docs --json            # answer + sources + tool calls as JSON
uv run ragbot chat -c docs                             # interactive, keeps conversation memory; 'exit' to quit
```

### API: headless HTTP server
```bash
uv sync --extra api
uv run ragbot api                                      # http://127.0.0.1:8001  (--host / --port / --reload)
curl -X POST localhost:8001/ask -H 'Content-Type: application/json' \
     -d '{"question": "How far is Mars from the Sun?", "collection": ["sample"]}'
```
`POST /ask` body: `question` (required), `collection` (list), `top_k`, `mode` (`agent`|`query`), `session_id`
(reuse for conversation memory), `include_sources` (default true). Response: `{"answer", "sources": [{source,
collection, score, text}], "mode", "session_id"}`. `GET /health` for liveness; interactive docs at `/docs`.
Same profile/env config as the CLI.
The API has **no authentication**, including `/docs` and `/openapi.json`. Keep the default `127.0.0.1:8001` binding on a trusted machine. Do not expose it publicly. `/ask` accepts up to 65,536 body bytes and 4,096 question characters. Errors return `{"code":"..."}`: `body_too_large` (413), `invalid_request` (400/422), `configuration_error` (400) or `ask_failed` (500).

By default, request logs contain metadata, not questions or passages. Only set `RAGBOT_LOG_LEVEL=DEBUG` for local troubleshooting: it can print private questions, passages and answers.

Code: [src/ragbot/api/server.py](src/ragbot/api/server.py).

### UI: browser chat
```bash
uv sync --extra ui
uv run ragbot ui                                       # http://localhost:8000
uv run ragbot ui --host 0.0.0.0 --port 9000 --watch    # --watch reloads on code changes
```
Pick collections in the gear (settings) panel; click a source chip to read the passage. The UI is chat-only (no
upload). It uses the same profile/env config as the CLI, so `RAGBOT_PROFILE=openai uv run ragbot ui` works.

### Manage collections
```bash
uv run ragbot collections            # name <tab> chunk count
uv run ragbot reset docs             # delete a collection (vectors + docstore)
```

### Evaluate: retrieval and response quality
A separate module (`src/ragbot/evaluation/`) scores the agent with LlamaIndex evaluators. It only reads from the app; nothing in the main code is changed.

Steps:
1. **Ingest the corpus** the questions are about (`ragbot ingest`). To get retrieval metrics, ingest an HF dataset with `id_column` set, so each document keeps the id the eval set refers to. Without `id_column` the row index is the id.
2. **Pick an eval dataset** on HuggingFace and note its question and answer column names (add `--id-field` for the column holding the relevant document's id).
3. **Run it:**
```bash
uv run python -m ragbot.evaluation \
  --dataset https://huggingface.co/datasets/org/name \
  --question-field question --answer-field answer \
  --id-field doc_id --limit 50 -p ollama_local -o eval_report.json
```
4. **Read the results:** a summary prints to the terminal; per-sample details (retrieved ids, answers, judge feedback) go to the JSON file.

| Metric group | Metrics | Needs |
|---|---|---|
| Retrieval (`RetrieverEvaluator`) | hit_rate, mrr, precision, recall, ap, ndcg | ground-truth doc id per question |
| Response (`--metrics`, comma list) | correctness (1-5 + pass rate), semantic_similarity, faithfulness, relevancy | reference answer; judge LLM |

Useful options: `--subset/--split`, `--limit 0` (all rows), `--no-retrieval` / `--no-response`, `--metrics correctness,faithfulness`, `--judge-profile <profile>` (use a different LLM as judge; default is the app's LLM), `--mode agent|query`, `--top-k`, `--collection`, `--concurrency`, `--hf-token-env HF_TOKEN` (private datasets). Run `--help` for all.

From Python: `from ragbot.evaluation import EvalDatasetConfig, load_eval_samples, evaluate`, then `await evaluate(app, samples)`.

### Global options
```bash
uv run ragbot -p openai ask "question"     # -p/--profile: config/profiles/<name>.yaml (or env RAGBOT_PROFILE)
uv run ragbot -v ingest ...                # -v/--verbose: INFO logging
```

### Python
```python
from ragbot.app import RagApp

app = RagApp.from_config(profile="ollama_local", collection="my_docs")
app.ingest("data/my_docs", chunk_size=512, chunk_overlap=50)

chunks = app.retriever.retrieve("what is X?", top_k=5)      # list[RetrievedChunk], JSON via .to_dict()
answer = app.answerer.ask_sync("what is X?", session_id="s1")  # Answer(text, sources, tool_calls)
# async: await app.answerer.ask(...) / async for ev in app.answerer.stream(...)
```
`from_config` shorthands: `collection`, `chunk_size`, `chunk_overlap`, `top_k`, `mode`. Any other setting can be
passed with a dotted key: `RagApp.from_config(**{"llm.model": "qwen2.5", "agent.type": "react"})`.
Evaluation lives outside the package: call `retrieve` first, then loop your questions through `ask_sync` and compare.

## Configuration

### How settings are resolved
Lowest to highest priority, later layers override earlier ones (dicts are merged key by key):

1. [config/default.yaml](config/default.yaml): the base for everything
2. `config/profiles/<profile>.yaml`: chosen with `-p <name>` or `RAGBOT_PROFILE=<name>`
3. `RAGBOT__SECTION__KEY` environment variables (also read from `.env` in the working directory only; exported values take precedence)
4. Explicit overrides: CLI flags (`--chunk-size`, `-c`, `-k`, `-m`) or `RagApp.from_config(...)` arguments

Unknown keys are rejected (typos fail loudly). The config folder is `./config` in the current directory, or set
`RAGBOT_CONFIG_DIR` to point elsewhere.

### How to update configs
- **Change a default for everyone:** edit `config/default.yaml`.
- **Switch model/provider:** use or create a profile. Copy one, keep only the keys you change, then run with `-p`:
  ```bash
  cp config/profiles/openai.yaml config/profiles/groq.yaml    # edit it
  uv run ragbot -p groq ask "question"
  ```
  Bundled profiles: `ollama_local`, `openai` (any OpenAI-compatible endpoint), `hf_api`, `hf_local`.
- **One-off tweak without editing files:** env var, e.g. `RAGBOT__LLM__MODEL=qwen2.5 uv run ragbot ask "..."`.
- **Add data to ingest:** append an entry under `data_sources` (see below), then `uv run ragbot ingest -s <name> -c <collection>`.
- **After changing embedding model or chunk settings:** re-ingest with `--reset` (or use a new collection name).

### Env var override syntax
`RAGBOT__<SECTION>__<KEY>=<value>`: double underscore separates levels, case-insensitive, value parsed as YAML
(so numbers, booleans, lists and `{a: b}` maps work).

```bash
RAGBOT__CHUNKING__CHUNK_SIZE=256
RAGBOT__LLM__TEMPERATURE=0
RAGBOT__LLM__IS_FUNCTION_CALLING_MODEL=false
RAGBOT__RETRIEVAL__TOP_K=8
RAGBOT__STORE__COLLECTION=papers
RAGBOT__LLM__EXTRA='{num_ctx: 8192}'          # provider-specific kwargs
```
Lists such as `data_sources` are replaced whole, not merged: define them in YAML.

### Full reference with examples and possible values

#### `llm`
| Key | Default | Possible values / example |
|---|---|---|
| `provider` | required | `ollama`, `openai_like`, `huggingface_api`, `huggingface` |
| `model` | required | provider's model id: `llama3.2`, `gpt-4o-mini`, `meta-llama/Llama-3.1-8B-Instruct`, `Qwen/Qwen2.5-1.5B-Instruct` |
| `base_url` | none | `http://localhost:11434` (Ollama), `https://api.openai.com/v1`, `https://api.groq.com/openai/v1`, `http://localhost:1234/v1` (LM Studio). Required for `openai_like`. |
| `base_url_env` | none | name of an env var holding the URL (e.g. `OPENAI_BASE_URL`); wins over `base_url` when set |
| `api_key_env` | none | name of the env var holding the key (e.g. `OPENAI_API_KEY`). Omit for keyless local servers. |
| `token_env` | none | name of the env var holding a HuggingFace token (e.g. `HF_TOKEN`) |
| `temperature` | `0.1` | `0.0`-`2.0`; `0` = deterministic |
| `max_tokens` | none | max generated tokens, e.g. `1024` |
| `context_window` | none | model context size in tokens, e.g. `8192` |
| `is_chat_model` | `true` | `false` for completion-only endpoints (`openai_like`) |
| `is_function_calling_model` | `false` | `true` if the model supports native tool calling (OpenAI, llama3.2, qwen2.5...). Drives `agent.type: auto`. |
| `request_timeout` | `120.0` | seconds; raise for slow local models |
| `extra` | `{}` | extra kwargs passed straight to the llama_index class, e.g. `{num_ctx: 8192}` for Ollama |

#### `embedding`
Same `provider`, `model`, `base_url`, `base_url_env`, `api_key_env`, `token_env`, `extra` as `llm`, plus:

| Key | Default | Possible values / example |
|---|---|---|
| `model` | required | `nomic-embed-text` (Ollama), `text-embedding-3-small` (OpenAI), `BAAI/bge-small-en-v1.5` (HF) |
| `batch_size` | `32` | texts per embedding request |
| `max_input_tokens` | none | model's max input, e.g. `2048`, `512`, `8191`; logs a warning if `chunk_size` exceeds it (HF local also uses it as max length) |

#### `chunking`
| Key | Default | Possible values / example |
|---|---|---|
| `chunk_size` | `512` | tokens, `> 0`. Smaller = more precise hits, larger = more context per hit. Keep under `embedding.max_input_tokens`. |
| `chunk_overlap` | `64` | tokens, `>= 0` and `< chunk_size` |
| `splitter` | `sentence` | only `sentence` |

#### `store`
| Key | Default | Possible values / example |
|---|---|---|
| `backend` | `chroma` | only `chroma` |
| `persist_dir` | `./storage/chroma` | any writable path |
| `docstore_dir` | `./storage/docstore` | any writable path |
| `collection` | `default` | default collection name used when `-c` is not given |

#### `retrieval`
| Key | Default | Possible values / example |
|---|---|---|
| `top_k` | `5` | chunks returned per search (CLI: `-k`) |
| `similarity_cutoff` | none | drop chunks scoring below, e.g. `0.4` (CLI: `--cutoff`) |

#### `agent`
| Key | Default | Possible values / example |
|---|---|---|
| `mode` | `agent` | `agent` (LLM decides when/what to search) or `query` (always retrieve, then answer). CLI: `-m`. |
| `type` | `auto` | `auto` (function agent if `is_function_calling_model`, else ReAct), `function`, `react` |
| `max_iterations` | `8` | cap on agent reasoning/tool steps |
| `system_prompt` | built-in | any string to replace the default prompt |
| `max_sessions` | `100` | chat sessions kept in memory (oldest evicted) |
| `memory_token_limit` | `4000` | conversation memory per session, in tokens |

#### `data_sources` (list)
Every entry needs `type` and `name`; optional `collection` sends it to a specific collection (precedence: `-c` flag > the entry's `collection` > `store.collection`).

```yaml
data_sources:
  # Folder (recursive scan) or a single file ("file" behaves the same; path decides)
  - {type: folder, name: sample, path: ./data/sample, recursive: true,
     required_exts: [".md", ".txt", ".pdf"], exclude: ["*/drafts/*"]}
  - {type: file, name: handbook, path: ./docs/handbook.pdf, collection: handbook}

  # HuggingFace dataset
  - type: hf_dataset
    name: squad
    link: https://huggingface.co/datasets/rajpurkar/squad   # or repo_id: rajpurkar/squad
    split: train
    text_column: "{title}\n{context}"
    metadata_columns: [id, title]
    id_column: id
    limit: 5000
    dedupe_text: true
    collection: squad
```

| Type | Key | Meaning / possible values |
|---|---|---|
| `folder`, `file` | `path` | **required**; directory or file. `~` allowed. |
| | `recursive` | `true` (default) / `false`, folders only |
| | `required_exts` | only these extensions, e.g. `[".md", ".pdf"]` |
| | `exclude` | glob patterns to skip |
| `hf_dataset` | `link` or `repo_id` | **required**; HF dataset URL or `owner/name` |
| | `subset` | dataset config name |
| | `split` | default `train` (a link containing a split picks it up) |
| | `revision` | branch / tag / commit |
| | `text_column` | column name, list of names (joined by newline), or template `"{a}\n{b}"`. Omit to auto-detect (check with `ragbot sources inspect`). |
| | `metadata_columns` | columns stored as metadata for citations/filters |
| | `id_column` | column used as stable document id |
| | `limit` | max rows to ingest |
| | `dedupe_text` | `true` to skip identical texts |
| | `streaming` | `true`/`false`: stream rows instead of downloading the whole dataset. Defaults to `true` when `limit` is set. |
| | `token_env` | env var name of an HF token for private/gated datasets |

#### Example profile
`config/profiles/groq.yaml`: only the keys that differ from `default.yaml`:
```yaml
# Needs: uv sync --extra openai-like ; GROQ_API_KEY in .env
llm:
  provider: openai_like
  model: llama-3.3-70b-versatile
  base_url: https://api.groq.com/openai/v1
  api_key_env: GROQ_API_KEY
  is_function_calling_model: true
# Groq has no embeddings: keep local ones
embedding: {provider: ollama, model: nomic-embed-text, base_url: http://localhost:11434}
```

## Environment variables

Put them in `.env` (copy from [.env.example](.env.example); gitignored) or export them in your shell. Config files
store only the **names** of secret variables, never the values.

| Variable | Required | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | for the `openai` profile | API key for any OpenAI-compatible endpoint (name referenced by `api_key_env`). Not needed for keyless local servers. |
| `OPENAI_BASE_URL` | optional | Endpoint URL, used when a profile sets `base_url_env: OPENAI_BASE_URL` (overrides `base_url`). |
| `HF_TOKEN` | for `hf_api` profile, private/gated HF datasets | HuggingFace token (name referenced by `token_env`). |
| `RAGBOT_PROFILE` | optional | Default profile name (same as `-p`), e.g. `ollama_local`, `openai`. |
| `RAGBOT_CONFIG_DIR` | optional | Folder containing `default.yaml` and `profiles/` if not `./config`. |
| `RAGBOT__SECTION__KEY` | optional | Override any config value, e.g. `RAGBOT__CHUNKING__CHUNK_SIZE=256`. See [syntax](#env-var-override-syntax). |

Any variable name works as a secret: set `api_key_env: MY_KEY` in a profile and `MY_KEY=...` in `.env`. A missing
required variable fails with `Environment variable X is not set`.

## Things worth knowing
- Chunk sizes are in tokens. Keep `chunk_size` under your embedding model's max input (`embedding.max_input_tokens` triggers a warning).
- A collection remembers its embedding model and chunk settings; mixing them raises an error. Use one collection per experiment, or `--reset`.
- The UI is chat-only (no upload; the composer's file attach is disabled in `.chainlit/config.toml`). Pick collections in the settings (gear) panel; click a source chip to read the passage.
- Chroma allows one writing process at a time: don't run `ragbot ingest` while another process is writing.
- Agent mode needs a model with reliable tool calling; otherwise use `agent.type: react` or `--mode query`.
- Secrets are never printed by the CLI or stored in config.

## Tests
`uv run pytest` (no network; mocks for LLM and embeddings).
