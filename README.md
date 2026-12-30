# ap-management strategy: query, source decomposition

The library behind ap-management's **query strategy**: a question over one or more
datasets becomes one SQL query, then a query plan (leaf tables, joins, post-operations)
that ap-management turns into an AP. Cloned from Alessandra Cicciarelli's
[demo_gateway_provenance](https://github.com/AleCicciarelli/demo_gateway_provenance)
(history kept, remote `upstream`); MIT licence.

```bash
# Core: planning, matching, llm prompts, explanation helpers (sqlglot + requests only)
pip install "ap-management-strategy-query-source-decomposition @ https://github.com/LIG-DAISY-MoMa/ap-management-strategy-query-source-decomposition/releases/download/v0.1.0/ap_management_strategy_query_source_decomposition-0.1.0-py3-none-any.whl"
# Extras: [rag] (retrieval/: faiss, torch, embedding models), [api] (the demo gateway)
```

```python
from gateway_provenance.planning.nl_to_sql import resolve_query
from gateway_provenance.planning.planner import build_query_plan

schema = {"f1__circuits": {"columns": ["circuitId", "name", "country"]}, ...}
sql = resolve_query(question, schema, generate=my_llm)["sql"]  # generate: prompt -> text
plan = build_query_plan(sql)  # plan.leaf_tasks, plan.joins, plan.post_ops
```

The import package keeps her name, `gateway_provenance`, so her later commits merge
cleanly. Releases: push a tag `vX.Y.Z` matching `pyproject.toml`; the Library workflow
checks the core wheel without extras and attaches it to a GitHub release. The two
fine-tuned adapters under `models/` (`*.gguf`, Git LFS, used only by the demo's
docker-compose) are not stored here: get them from the upstream repository.

To work on it, open the folder in VS Code and **Reopen in Container** (`.devcontainer/`,
Python 3.12 as in CI): the core is installed in editable mode; `python -m pytest -q tests` runs
the tests, as the Library workflow does. Each change gets a row in `CHANGES_FROM_UPSTREAM.md`.

The rest of this file is the original demo documentation.

---

## Demo Provenance LLM Gateway

The gateway answers queries over CSV datasets using a choice of source-backed RAG,
direct source tables, and LLM-generated records. The browser shows the query plan,
per-table pipeline choices, answers, provenance, source tuples, and confidence.

SQL execution belongs to the external AP Explanation service, backed by
PostgreSQL/ProvSQL. The gateway plans queries and prepares evidence; it does not
run SQL through SQLite. The sections below describe the modules, request flow,
execution pipelines, configuration, local tools, and verification commands.

## Repository layout

```text
src/gateway_provenance/   Python application package
  api/                   HTTP routes and request models
  planning/              SQL planning, NL translation, pipeline recommendations
  pipelines/             Iterative execution
  retrieval/             Embeddings, FAISS, and model context budgets
  matching/              Semantic matching and join rewriting
  explanation/           CSV evidence, AP integration, probabilities, comparison
  datasets/              Built-in schema definitions
  llm/                   Prompts and response templates
ui/                      Browser interfaces and shared controller
scripts/data/            Dataset download, export, and schema preparation
scripts/indexing/        Local document and FAISS builders
scripts/diagnostics/     Retrieval, embedding, and AP inspection tools
scripts/start.sh         Gateway launcher
tests/                   Offline Python/UI checks and service integration checks
datasets/                Source CSVs, schema metadata, and sample questions
artifacts/               Generated indexes, logs, shared evidence, and diagnostics
docs/guides/             Application and dataset guides
docs/history/            Historical design and review notes
```

Tests and guides are tracked. Large optional CSVs and generated artifacts are
ignored; existing TPCH, F1, and Wikidata source files remain versioned. Dataset
names in API requests are unchanged. The research evaluation runners, cluster
launchers, paper, and recorded demo material have been removed.

For local development, create a virtual environment and install the package:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
# With the model and AP services configured:
.venv/bin/uvicorn gateway_provenance.api.app:app --host 127.0.0.1 --port 9000
```

Run local commands from the repository root. Asset paths resolve from that root;
set `GATEWAY_ROOT` when launching an installed package from another directory.
Environment overrides for data/index paths remain supported. The dataset and
indexing commands are included below.
After updating an existing checkout, rebuild/recreate the gateway to pick up the
new package entry point and mounts: `docker compose up -d --build gateway`.
The browser demo remains available at `/ui/demo`.

## Start the system

Install Docker Compose, Git, and Git LFS. From a checkout:

```bash
git lfs pull
cp .env.example .env
# Edit .env with your model endpoint, key, and model name.
docker compose up -d --build
docker compose ps
```

Compose starts the gateway, Ollama, a one-shot model initializer, AP Explanation,
its dedicated PostgreSQL/ProvSQL database, and Redis. The default gateway provider
is an OpenAI-compatible endpoint; set `PLANNER_LLM_PROVIDER=ollama` in `.env` to
use local inference. Ollama is also the configured remote-provider fallback.
The initializer pulls the base model and creates the fine-tuned model tags from
`models/`; those model files require Git LFS. Building the gateway caches embedding
models and can require network access and substantial disk space.

Open [the demo](http://127.0.0.1:9006/ui/demo) or
[the technical workspace](http://127.0.0.1:9006/ui/technical).
`/ui` opens the technical workspace. Both use the same backend; the demo hides
technical details rather than enforcing different permissions.

The gateway listens on `127.0.0.1:9006`; AP uses host port `5002`. Ollama,
PostgreSQL, and Redis communicate on the Compose network. Inspect progress with:

```bash
docker compose logs -f gateway explanation_app
curl http://127.0.0.1:9006/v1/models
```

AP receives query inputs through staged CSV files in the shared bucket.

## Components and Docker Compose wiring

[`docker-compose.yml`](docker-compose.yml) defines these services. Service names
are DNS names inside the Compose network; `localhost` inside a container refers
to that container, not to the host or another service.

| Service | Role and image | Address / storage |
| --- | --- | --- |
| `gateway` | Python FastAPI application, served by Uvicorn; built from the local `Dockerfile` or supplied as `ghcr.io/alecicciarelli/demo_gateway_provenance:latest` | Host `127.0.0.1:9006` → container port `9000`; source/UI bind mounts, dataset/index directories, `./artifacts/logs`, and `./artifacts/bucket` |
| `ollama` | Local model server and gateway fallback, `ollama/ollama` | Internal `http://ollama:11434`; model cache in `ollama_data` |
| `ollama-init` | One-shot initializer using the Ollama image; pulls `llama3:8b` and creates the NL/SQL fine-tuned tags from `models/` | Shares `ollama_data` and the `./models` mount; successful exit is expected |
| `explanation_app` | External AP Explanation service, `ghcr.io/datagems-eosc/datagems-eosc/ap-explanation:v1.1.1`; executes SQL and computes provenance/probability outputs | Gateway uses `http://explanation_app:5000`; host port `5002` maps to `5000`; `./artifacts/bucket` is mounted at `/mnt/s3` |
| `explanation-postgres` | AP's dedicated PostgreSQL 17 / ProvSQL 1.12.0 database, `ghcr.io/datagems-eosc/postgres-provsql:17-v1.12.0` | Internal port `5432`; persistent volume `explanation_postgres_1_12_data`; default memory limit `2g` |
| `redis` | AP's Celery broker and result backend, `redis:7-alpine` | Internal `redis://redis:6379/0`; no persistent volume configured |

The gateway waits for Ollama to start, `ollama-init` to finish successfully, and
AP to start. AP waits for healthy PostgreSQL and Redis. Its own readiness is not
health-checked by Compose: a started container alone does not establish that an
end-to-end query will succeed. `scripts/start.sh` also checks Ollama's `/api/tags` before
launching `uvicorn gateway_provenance.api.app:app --host 0.0.0.0 --port 9000`.

The gateway writes evidence to `/shared_bucket`, which is the same host
`./artifacts/bucket` that AP sees at `/mnt/s3`. AP payloads identify these files with
`s3:/<filename>` URLs; this deployment uses the shared directory, not an AWS S3
upload. Both services must see the same files. Evidence is replaced between
runs; named database/model volumes persist across ordinary container restarts.

Useful operations from the repository root:

```bash
docker compose ps -a
docker compose logs --tail=100 gateway ollama-init explanation_app explanation-postgres redis
docker compose up -d --no-deps gateway  # When dependencies are already running.
docker compose restart gateway        # Reload changes to bind-mounted Python files.
docker compose up -d --build gateway  # Rebuild after Dockerfile/dependency changes.
docker compose stop                  # Stop services while retaining their data.
```

The default startup uses CPU inference; GPU reservations are commented out.
Embedding models are downloaded during the gateway build and loaded offline at
runtime. Python dependencies are listed in [`requirements.txt`](requirements.txt):
FastAPI/Pydantic/Uvicorn handle HTTP and validation, `requests` handles outgoing
HTTP calls, SQLGlot parses and rewrites SQL, and FAISS plus embedding libraries
provide retrieval. CSV files and schema profiles supply the source data; Redis
and AP's database do not replace the gateway's dataset files.

## FastAPI application and request lifecycle

The application is `app = FastAPI()` in [`src/gateway_provenance/api/app.py`](src/gateway_provenance/api/app.py). The same
process serves the HTML/JavaScript UI and JSON APIs. Pydantic request models
(`UiPlanRequest`, `UiRunRequest`, `ChatCompletionRequest`, and
`ProvenanceExplainRequest`) describe incoming bodies. Inspect the running
application's [Swagger UI](http://127.0.0.1:9006/docs),
[ReDoc](http://127.0.0.1:9006/redoc), or
[OpenAPI schema](http://127.0.0.1:9006/openapi.json) for generated field schemas.

Routes use synchronous Python handlers and blocking `requests` calls. FastAPI
runs ordinary synchronous handlers in its thread pool; browser streaming uses
worker threads and queues to forward progress while model/service calls block.
The startup command runs one Uvicorn process. The shared-bucket lock is local to
that process, so multiple workers/replicas sharing a bucket are not isolated.

A browser request follows this sequence:

1. `/ui/plan` resolves SQL or translates natural language, builds table tasks,
   and returns pipeline recommendations. It does not execute the query.
2. The client sends the returned SQL and plan to `/ui/run` or `/ui/run/stream`,
   with its per-table choices and source restrictions.
3. The gateway executes a SQL reference through AP, then acquires the selected
   evidence using source rows, RAG, or generation.
4. It exports evidence and any semantic mapping CSVs to the shared bucket,
   submits an analytical-pattern JSON request to AP, and polls for completion.
5. It returns answers, provenance/source annotations, comparison, timing,
   per-leaf diagnostics, and any errors.

No gateway authentication or authorization middleware is configured. The optional
`Authorization` header accepted by the chat/provenance routes is not validated
or forwarded as the model credential. Outgoing model authentication uses
`LLM_API_KEY`. The gateway is bound to host loopback, whereas AP's `5002` mapping
does not specify a loopback address. Demo and technical views share access to the
same backend; source-availability controls apply only to the current run.

## Run a query in the browser

1. Select a dataset and enter SQL or a natural-language question. Automatic
   detection is available; choose the input format explicitly when needed.
2. Prepare the plan. Natural language is translated using the dataset schema
   and configured gateway model. Inspect the resulting SQL before execution.
3. Review the recommended pipeline on each table card, change any choice if
   needed, and run the selection.
4. Compare the selected answer with the SQL reference, inspect provenance, and
   follow source links to the contributing tuples. The technical view also
   exposes prompts, retrieval context, matching assessments, and execution traces.

Each table card includes a recommendation and its reason. The gateway recommends
SQL when the source CSV is readable and has the required columns and row
identifiers. When the table has no CSV but readable, nonempty non-CSV data is
available, it recommends RAG. It recommends LLM internal when source data is
missing, incomplete, unreadable, or marked unavailable for the run. These checks
establish source structure, not factual completeness. Header-only CSV tables and
queries with no matching rows remain SQL cases. RAG is also available as a manual
selection.

The UI preselects recommendations and lets users restore them after an override.
Temporarily blocking a source selects LLM internal; restoring access restores the
previous choice. `/ui/plan` includes `pipeline_recommendation` on each table task.
Both execution endpoints preserve explicit choices and use current recommendations
for omitted choices. Completed run plans retain recommendations alongside the
executed pipeline choices.

The SQL reference runs first over permitted original source CSVs through AP,
without RAG or semantic rewriting. Selected evidence is then staged separately
and executed through AP. Comparison checks complete typed values and duplicate
counts, ignoring row order and provenance IDs. An unavailable/failed reference
or selected execution is not reported as a successful comparison. A LIMIT without
unique ordering can produce different valid subsets.

### Non-CSV RAG recommendations: current constraints

Non-CSV discovery looks directly in the dataset's configured CSV directory for
files whose stem exactly matches the table name, for example `drivers.pdf` or
`drivers.json`. The `rel_arxiv` dataset matches lowercase stems. Recognized
extensions are `.txt`, `.md`, `.pdf`, `.docx`, `.html`, `.htm`, `.json`, `.jsonl`,
`.xml`, `.tsv`, `.xls`, `.xlsx`, and `.parquet` (case-insensitive). A source CSV
takes precedence. Unrelated files, subdirectories, and schema metadata alone do
not establish data availability. Marking a table unavailable overrides both CSV
and non-CSV sources and recommends LLM internal.

**This adds a recommendation, not direct non-CSV execution.** RAG currently
retrieves row documents indexed from CSVs. The recognized extensions are discovery
hints, not implemented parsers: the check only verifies that a file can be opened
and contains bytes; it does not validate its format, required fields, or factual
coverage. Before running a non-CSV RAG recommendation, convert/extract the data
into CSV tables matching the dataset schema, supply the row identities required
by that dataset, and build or refresh its row FAISS index. The UI preselects RAG
and shows this limitation in the recommendation reason; planning does not ingest
or convert the file. A subsequent plan may recommend SQL once a usable CSV exists;
RAG can still be selected manually.

Direct document parsing, uploads, chunk indexing, document citations, and web
search are not implemented. Provenance and SQL reference comparison still depend
on CSV tables and row identities; placing a non-CSV file in the directory does
not make those features work. See the
[unstructured ingestion design](docs/guides/unstructured_data_ingestion.md) for
possible future ingestion paths.

## What each pipeline does

| Pipeline | Evidence prepared by the gateway | SQL filtering and execution |
| --- | --- | --- |
| SQL table | Every cached source row, with required columns and stable identities | AP evaluates the complete query; no local SQL predicate evaluator or pushdown. |
| RAG | FAISS retrieval followed by validated model copying of source rows | Ordinary extraction leaves predicates to AP. |
| RAG with pushdown | Predicates guide retrieval and model selection | Model selection is heuristic; AP still executes the complete query. |
| Iterative RAG | Join-guided retrieval and extraction with inherited bindings | Predicates guide prompts; AP executes the final query. |
| LLM internal | Generated records with per-row confidence assessment | Browser leaves become CSV evidence for AP; they are not verified source facts. |

Enabling iterative RAG on any browser leaf switches the entire query to iterative
RAG, overriding other pipeline choices. Each table is visited once. Other mixed
runs can pass records from completed, directly joined leaves to later leaves.
There is no automatic lookup of extra source facts to enrich generated records.

SQL leaves export unfiltered rows with `pushdown: false`. Consequently semantic
matching can see more candidates than a locally filtered implementation. Planner
columns include predicate and join columns so AP can evaluate the final query.
An explicit leaf SQL string is descriptive metadata; only the complete run SQL
is executed by AP.

Joins involving generated tables automatically use semantic relationship mappings
when original identifiers cannot be trusted. Trusted source-backed equality joins
are retained. The default sparse block matcher records explicit assessments;
only accepted `match` relationships enter mapping CSVs with weight 0.9.
`uncertain` and `unmatch` remain audit-only. These weights and model self-assessments
are estimates, not calibrated factual probabilities. Unsupported rewrites fail
explicitly. Semantic rewriting supports flat SELECT queries with distinct base
tables connected by supported inner-join equalities. Outer joins, self joins,
CTEs, subqueries, and composite or OR-based relationship conditions are rejected
when they cannot be rewritten safely. Matching publishes mappings only after
all required blocks and row assessments pass validation.

## Retrieval and batching

RAG searches the shared FAISS index progressively, starting at
`RETRIEVER_CANDIDATE_K` (Compose default 10) and doubling top-k. It accumulates
qualifying deduplicated source rows before calling the model. Search stops on
exhaustion, no new documents/rows, a below-threshold score, the discovery budget,
or the round cap. The minimum relevance is `RETRIEVER_MIN_SIMILARITY` (0.3).
Normal and iterative RAG do not expand linked-row metadata into source context.
An index is loaded or built lazily when retrieval first needs it; SQL-table runs
do not build a FAISS index.

`src/gateway_provenance/retrieval/rag_batching.py` remains active: it measures prompt size, reserves output space,
and splits evidence across model calls without discarding target/support pairs.
Returned rows are validated, deduplicated, and merged in source order. Exact
source values and identifiers are required. This validates copying, not retrieval
completeness. Aggregates over incomplete RAG evidence can be wrong.

| Setting | Purpose / default |
| --- | --- |
| `OLLAMA_NUM_CTX` | Ollama context window, 8192 |
| `RAG_CONTEXT_TOKENS` | Remote RAG window; falls back to `MATCH_CONTEXT_TOKENS`, then Ollama window |
| `MATCH_CONTEXT_TOKENS` | Remote semantic matching window; falls back to Ollama window |
| `LLM_MAX_TOKENS` | Output ceiling, 8192; RAG and automatic matching reserve at most a quarter of the context |
| `RAG_PROMPT_RESERVE_TOKENS` | Prompt wrapping/retry reserve, 1024 |
| `RAG_TOKENIZER_PATH` | Optional local tokenizer; otherwise UTF-8 byte estimates |
| `RETRIEVER_CONTEXT_WINDOWS` | Discovery budget multiplier, 1 |
| `RETRIEVER_NO_NEW_ROWS_PATIENCE` | Search rounds without new usable rows, 2 |
| `RETRIEVER_MAX_ROUNDS` | Search round cap, 10 |
| `MATCH_MODE`, `MATCH_BLOCK_ROWS` | Matching mode `block`, at most 8 rows per side before splitting |

Use context sizes supported by the deployed server. Explicit output exhaustion
splits RAG batches; a single row that still cannot fit fails. Matching also splits
on actual output exhaustion. Increasing a model window does not establish accuracy.

## Source availability and provenance

Mark **Source data unavailable** on a table card to block stored evidence for
that run. The UI selects LLM internal; the backend rejects SQL/RAG for that table
and excludes it from other leaves' retrieval. The reference reports unavailable
if the query needs a blocked source. Iterative RAG cannot be combined with these
restrictions. A new plan resets the setting. API callers use `unavailable_tables`
on `/ui/run` or `/ui/run/stream`.

Restrictions govern run evidence, not chat or standalone source-browser access.
Source files remain unchanged.

Source IDs survive staging and connect result derivations with source/generated
rows. SQL inputs have probability 1; RAG uses valid relevance scores; generated
rows use individual high/medium/low assessments (defaults 0.9/0.6/0.3). Unknown
input probabilities disable request-wide probability computation. AP combines
provenance derivations and returns result probabilities; the gateway does not
calculate them itself. Generated provenance identifies generated records, not
external factual citations. The shared bucket is overwritten between runs and
serialized by a process-wide lock; copy artifacts out for permanent storage.

## API behavior

Use `Content-Type: application/json` for POST bodies and pass `dataset`
explicitly for reproducible requests; otherwise the configured default is used
(`tpch` by code default).

| Method and route | Request / response |
| --- | --- |
| `GET /v1/models` | Available model/pipeline IDs in an OpenAI-style `data` list; a discovery check, not a model/AP health check |
| `POST /ui/plan` | SQL or question → resolved SQL, `query_resolution`, and table-task `plan` |
| `POST /ui/run` | Prepared SQL/plan plus execution choices → one JSON result |
| `POST /ui/run/stream` | Same body as `/ui/run` → newline-delimited JSON progress and final result |
| `POST /v1/chat/completions` | Model ID and messages → OpenAI-style completion, with mode-specific behavior below |
| `POST /v1/provenance/explain` | Question and JSON-encoded answer/provenance → resolved original rows, formulae, validation diagnostics, and optional model explanation |
| `GET /ui/data/source-table` | Query parameters `dataset`, `table`, optional `row_id` and zero-based `page`; returns `rows`, `total`, `page`, and `page_size` (100) |
| `GET /ui/csv` | HTML inspection of the current shared bucket |
| `GET /debug/ui` | HTML inspection of the last stored chat/provenance debug state; not a per-user run archive |

### Plan and execute a query

`POST /ui/plan` accepts `question`, optional explicit `sql`, `dataset`, and
`input_type` (`auto`, `sql`, or `nl`). A nonempty explicit SQL value takes
precedence. The response includes `sql`, `plan`, and `query_resolution`.
Execution endpoints use that SQL and do not translate it again. Generated queries
are validated as one flat SELECT over known dataset tables and columns; CTEs,
subqueries, set operations, and self joins are unsupported by the translator.

For example, prepare a source-only query without invoking NL-to-SQL:

```bash
curl --fail-with-body http://127.0.0.1:9006/ui/plan \
  -H 'Content-Type: application/json' \
  -d '{"dataset":"tpch","input_type":"sql",
       "sql":"SELECT n.n_name FROM nation n ORDER BY n.n_name LIMIT 5"}'
```

For natural-language input, send `question` and `input_type: "nl"`, for example
`{"dataset":"relf1","question":"Show me five driver surnames","input_type":"nl"}`.
Review the resolved SQL before execution.

`UiRunRequest` has these fields:

| Field | Required / default | Meaning |
| --- | --- | --- |
| `question` | Required string | Original question; also the fallback SQL text when `sql` is empty |
| `sql` | Required string | Prepared query; execution does not translate it again |
| `plan` | Required object | Returned plan, including `leaf_tasks`; prepare again after changing the query |
| `dataset` | Optional | Use the same dataset as planning |
| `leaf_pipeline_choices` | `{}` | Table name → pipeline ID, e.g. `{"nation":"sql-table"}`; omitted choices use current recommendations |
| `leaf_pipeline_options` | `{}` | Table name → `{"pushdown":false,"iterative":false}`; these flags specialize a `rag` choice |
| `unavailable_tables` | `[]` | Source tables blocked for this execution; their selected pipeline must be `llm-internal` |
| `semantic_matching` | `false` | Explicit semantic matching request; joins involving generated tables can activate matching automatically |
| `temperature` | `0.0` | Generation temperature; does not change deterministic source-table execution |

The following Python `requests` example plans and executes the same query. Run
it with project dependencies installed and the services running. The saved
request can also be used with the streaming endpoint.

```python
import json
from pathlib import Path
import requests

base = "http://127.0.0.1:9006"
sql = "SELECT n.n_name FROM nation n ORDER BY n.n_name LIMIT 5"
response = requests.post(
    f"{base}/ui/plan",
    json={"dataset": "tpch", "sql": sql, "input_type": "sql"},
    timeout=(10, 300),
)
response.raise_for_status()
prepared = response.json()
payload = {
    "question": sql,
    "sql": prepared["sql"],
    "dataset": prepared["dataset"],
    "plan": prepared["plan"],
    "leaf_pipeline_choices": {"nation": "sql-table"},
}
Path("run_request.json").write_text(json.dumps(payload), encoding="utf-8")
response = requests.post(f"{base}/ui/run", json=payload, timeout=(10, 900))
response.raise_for_status()
result = response.json()
if result.get("errors"):
    raise RuntimeError(result["errors"])
print(json.dumps({key: result[key] for key in ("answer", "comparison", "execution_metrics")}, indent=2))
```

The example's timeout tuples are client-side connect/read limits, not whole-query
deadlines. A successful response includes `answer`, `plan`, `leaf_outputs`,
`rows_by_id`, `pipeline_choices`, `annotations`, `explanations`,
`semantic_matching`, `comparison`, `execution_metrics`, and `errors`.
`comparison.status` is `complete` or `unavailable`; inspect its `reference`
status/error as well as `answers_equal`, shared/missing/extra counts when present.
Selected execution timings exclude the preceding SQL reference execution.

### Browser progress streaming

As an alternative to the synchronous execution above, submit its saved body to:

```bash
curl --no-buffer --fail-with-body http://127.0.0.1:9006/ui/run/stream \
  -H 'Content-Type: application/json' \
  --data-binary @run_request.json
```

This starts a new execution. The response is `application/x-ndjson`, with one JSON
object per line, not SSE. Events have a `type` and event-specific fields:
`start`, `reference_start`, `reference_done`, `leaf_start`, `leaf_context`,
`leaf_done`, model/matching progress, `csv_done`, `ap_explanation_done`,
`answer_done`, and finally `complete` with a `result` object. An `error` event
can be followed by `complete` containing diagnostics; `fatal_error` terminates
the run without a successful final result. Iterative execution can emit
`heartbeat` events during long stages. Read incrementally and check both error
events and `complete.result.errors`; HTTP 200 alone does not establish success.

### OpenAI-compatible chat and provenance explanation

Chat accepts the same input-format selector, but finalization depends on the mode:

| `/v1/chat/completions` model | Result |
| --- | --- |
| `rag`, `rag-pushdown` | Extraction trace, without final AP execution |
| `rag-explanation`, `rag-iterative` | Extraction followed by AP execution |
| `sql-table` | Source CSVs executed through AP |
| `llm-internal` | Direct generated answer and assessment |
| Base/fine-tuned model IDs | Direct model baseline |

`planner-only` and `planner-first` remain aliases for `rag`;
`iterative-join-aware` aliases `rag-iterative`. Derived modes may be accepted
without appearing in `/v1/models`.

Chat requires `model` and `messages` (objects with string `role` and `content`),
and accepts `dataset`, `input_type`, `temperature`, and `stream`. The last user
message supplies the query. The current handler returns one JSON completion
even when `stream: true` is supplied; use `/ui/run/stream` for browser progress.
Extra compatibility fields are accepted but are not generally implemented.
The response contains `choices[0].message.content`, `query_resolution`, and
placeholder zero-valued token `usage`, not measured token accounting.

```bash
curl http://127.0.0.1:9006/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"sql-table","dataset":"tpch","input_type":"sql",
       "messages":[{"role":"user","content":"SELECT n.n_name FROM nation n"}]}'
```

For natural-language input, use the same endpoint with `input_type: "nl"` and a
question in the last user message. The gateway translates and validates the
question before running the selected mode. For example:

```bash
curl http://127.0.0.1:9006/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"sql-table","dataset":"relf1","input_type":"nl",
       "messages":[{"role":"user","content":"Show me five driver surnames"}]}'
```

`POST /v1/provenance/explain` requires `question` and `answer_json`; the latter
is a **JSON string**, not an array-valued body field. Its decoded value must be
an array of objects with exactly `result` and `provenance`, for example
`[{"result":{"name":"example"},"provenance":[["source-row-id"]]}]`.
Each inner list is a witness containing string row IDs. Optional fields are
`dataset`, `model`, and `temperature`. This route resolves original dataset IDs;
it is separate from AP execution and does not resolve a generated run snapshot.
Inspect `missing_ids` and `validation_errors` even on HTTP 200. Its optional
natural-language explanation uses Ollama directly, with `OLLAMA_MODEL_EXPLAIN`
(code default `deepseek-r1:70b`), which `ollama-init` does not install.

## Outgoing APIs and AP Explanation requests

| Caller → service | HTTP request and configuration |
| --- | --- |
| Gateway → OpenAI-compatible model | `POST ${LLM_API_BASE}/chat/completions`; JSON `model`, `messages`, `temperature` where supported, `max_tokens`, and `stream`; optional Bearer header from `LLM_API_KEY` |
| Gateway → Ollama | `POST ${OLLAMA_HOST}/api/generate`; JSON `model`, `prompt`, `stream:false`, and `options` containing `temperature`, `num_ctx`, and `num_predict` |
| Gateway → AP | `POST ${EXPLANATION_URL}${EXPLANATION_ENDPOINT}?probability=true` (or `false`); analytical-pattern graph JSON, not the gateway's plan or a multipart CSV upload |
| Gateway → AP task status | `GET ${EXPLANATION_URL}/api/v1/aps/explanation/{task_id}` until terminal status or polling timeout |

Set `LLM_API_BASE` to the provider's API root, including `/v1` if required;
the gateway appends `/chat/completions`. `LLM_API_MODEL` selects the remote model,
with comma-separated `LLM_API_MODEL_ALIASES` tried on unsuccessful HTTP responses.
`LLM_TIMEOUT` defaults to 200 seconds for outgoing gateway model calls.
Compose defaults `LLM_SSL_VERIFY` to `false` (the Python code alone defaults to
`true`); set it explicitly for the endpoint's certificate setup. AP receives its
own model settings from Compose and can use `EXPLANATION_LLM_API_MODEL` as an
override. The gateway's Ollama fallback does not configure AP's model client.

[`src/gateway_provenance/explanation/create_ap_template.py`](src/gateway_provenance/explanation/create_ap_template.py) builds AP's graph with
`Analytical_Pattern`, `Provenance_SQL_Operator` (containing the SQL), `CsvSet`,
and `CSV` nodes. Edges connect the pattern to the operator, the CSV set to the
operator, and the set to each file. CSV nodes contain `contentUrl: "s3:/name.csv"`
and, when applicable, `probabilityColumn`. Generate a request for an **already
staged** file from the repository root:

```bash
python src/gateway_provenance/explanation/create_ap_template.py > ap_request.json
```

That script's example references `customer.csv` and `nation.csv`; it does not
stage them. For other queries/files call `build_ap_csv_template()` with the
corresponding SQL, filenames, delimiter, and optional probability-column map.
Only submit after the named files are present in the shared bucket:

```bash
curl --fail-with-body 'http://127.0.0.1:5002/api/v1/aps/explanation?probability=true' \
  -H 'Content-Type: application/json' --data-binary @ap_request.json
# If the response contains task_id (or id), poll that identifier:
curl --fail-with-body http://127.0.0.1:5002/api/v1/aps/explanation/REPLACE_WITH_TASK_ID
```

[`ExplanationClient`](src/gateway_provenance/explanation/explanation_client.py) accepts POST status 200, 201, or
202. A response containing `task_id` or `id` starts polling; otherwise the JSON
is returned directly. Polls must return HTTP 200. `success`, `completed`, and
`done` are successful terminal statuses; `failure`, `failed`, `error`, and
`revoked` raise errors. Browser answer extraction reads `result.derivations`.
The client normalizes CSV table names for AP while preserving SQL aliases.

`EXPLANATION_REQUEST_TIMEOUT` is 300 seconds in Compose: the POST has that
request timeout, then polling has a separate deadline of the same duration.
The default poll interval is 2 seconds. Polling timeout includes the task ID
and last status and **does not cancel the AP task**. Before resubmitting,
inspect the existing task; do not overwrite its bucket files while it may still
be using them. `ExplanationClient` supports an optional Bearer token, but the
gateway's current client construction does not pass one.

## Error handling and troubleshooting

| Where | Observable behavior | What to inspect |
| --- | --- | --- |
| Request-body/query-parameter validation | FastAPI HTTP 422 with structured `detail` entries | Required fields, JSON types, and the generated OpenAPI schema |
| Empty/invalid input or unsupported pipeline/restriction | HTTP 400 with `{"detail":"..."}` on explicit validation paths | Input format, returned plan, pipeline IDs, blocked tables, and unsupported SQL constructs |
| NL-to-SQL provider failure | HTTP 502 after applicable gateway fallback fails | Model endpoint/key/model configuration and model/fallback logs |
| Missing UI asset, source table, or source tuple | HTTP 404 | Checkout files, dataset mounts, table name, and original row ID |
| Unhandled planning/execution failure | HTTP 500 on the corresponding non-streaming route | Container traceback and JSONL gateway events; not every SQL parse error is mapped to HTTP 400 |
| SQL reference failure/unavailable source | Run may still return HTTP 200; `comparison.status` is `unavailable`, with `comparison.reference.status` `failed` or `unavailable` | Reference error and source restrictions; selected execution can proceed independently |
| Selected AP/matching finalization failure | `/ui/run` can return HTTP 200 with `errors` containing `ap-explanation: ...`; comparison is unavailable | `errors`, `leaf_outputs`, AP task status, and service logs; an empty answer alone is not proof of no matching data |
| Failure after streaming headers were sent | NDJSON `error` or `fatal_error`; HTTP status remains 200 | Consume the whole stream and inspect final diagnostics, not only the HTTP status |
| Standalone provenance explanation failure | Missing IDs or model errors can appear in `missing_ids` / `validation_errors` on HTTP 200 | Original row IDs and availability of the selected Ollama explainer model |

For remote model failures, the gateway opens a process-wide circuit breaker
(`LLM_CIRCUIT_BREAKER_SECONDS`, default 300) and uses the configured Ollama
fallback when enabled. Subsequent requests skip the remote attempt until the
breaker expires. Compose enables fallback to `llama3:8b`. If both providers
fail, diagnostics include both failures. Generation/output-limit failures are
handled separately from endpoint outages: RAG/matching can split oversized
batches, and irreducible failures remain visible. A fallback with a smaller
context window can require rerunning with the Ollama provider to rebuild batches.
These are per-call limits and recovery paths, not a whole-query timeout or an
unlimited retry policy. There is no automatic AP POST resubmission.

For a startup or execution problem:

1. Run `docker compose ps -a` and inspect `ollama-init` logs. The gateway cannot
   start through normal Compose dependency ordering until initialization succeeds.
2. Read gateway/AP logs with the commands above. Gateway events are also written
   to `./artifacts/logs/provsql_gateway_logs.jsonl` by default, including model failures,
   fallback transitions, AP requests, and UI errors.
3. Check `GET /v1/models` for gateway responsiveness; then use a small SQL-table
   query to exercise shared-file staging, AP, PostgreSQL, and result polling.
   Test RAG/model-backed paths separately.
4. For missing CSVs, verify dataset mounts and the shared bucket's two container
   paths. For offline embedding-load errors, rebuild the image with the required
   model cached. For AP failures, inspect `explanation_app`, `redis`, and
   `explanation-postgres` logs and retain the task ID.
5. Preserve responses and bucket artifacts before another run replaces them.
   Requests and diagnostics can contain source data, prompts, and model outputs.

## Python modules

All paths in the following tables are relative to `src/gateway_provenance/`.
The package separates reusable planning, retrieval, matching, and AP integration
code. The API module coordinates these components and owns the shared runtime
state; it still contains the model HTTP clients and leaf execution helpers.

### Application entry point, request models, and paths

| Module | Main interfaces | Responsibility |
| --- | --- | --- |
| `api/app.py` | `app`, `/ui/plan`, `/ui/run`, `/ui/run/stream`, chat and provenance routes | Creates the FastAPI application; reads environment configuration; maintains dataset definitions, CSV caches, source-row lookup indexes, and lazy embedding/index instances. Resolves input, dispatches leaf pipelines, calls remote/Ollama models, validates extracted/generated rows, stages evidence, invokes AP, and annotates results. It also serves UI assets, streams progress, logs events, manages the remote-provider circuit breaker, and serializes shared-bucket execution. |
| `api/models.py` | `ChatMessage`, `ChatCompletionRequest`, `ProvenanceExplainRequest`, `UiPlanRequest`, `UiLeafPipelineOptions`, `UiRunRequest` | Defines Pydantic request bodies and defaults. Run requests carry prepared SQL, a plan, explicit per-table choices/options, and unavailable sources. Chat requests allow extra compatibility fields. |
| `paths.py` | `PROJECT_ROOT` | Resolves the repository asset root from `GATEWAY_ROOT` or the current working directory. UI and default data/index paths use this root, so launch local commands from the repository root unless an explicit root is supplied. |

### Planning and pipeline selection

| Module | Main interfaces | Responsibility |
| --- | --- | --- |
| `planning/nl_to_sql.py` | `resolve_query()` | Classifies SQL versus natural-language input. Direct SQL passes through to planning. Natural language is translated with a schema-constrained model prompt, parsed as a single read-only SELECT, checked for supported query structure, and qualified against known tables/columns. It repairs unambiguous identifier casing and rejects invented or ambiguous references. Returns the resolved SQL and translation metadata. |
| `planning/planner.py` | `build_query_plan()`, `QueryPlan`, `LeafExtractionTask` | Uses SQLGlot to identify base tables, aliases, projections, local predicates, join keys, aggregates, grouping, ordering, and limits. Produces per-table extraction tasks plus query-level operations and warnings. Required leaf columns include columns needed by predicates and joins. The plan describes evidence acquisition; AP executes the final SQL. |
| `planning/pipeline_recommender.py` | `recommend_leaf_pipelines()` | Checks source CSV headers, required columns, provenance identities, readability, and run-level source restrictions. Recommends `sql-table` for usable CSVs, `rag` for table-matched non-CSV data when the CSV is absent, and `llm-internal` otherwise, with a reason code and explanation per table. Non-CSV RAG recommendations explain the CSV conversion/indexing requirement. It does not evaluate predicates or call a model. |
| `datasets/tpch_schema_info.py` | `SCHEMA_INFO` | Supplies TPCH table/column descriptions, primary and foreign keys, and provenance row-ID column names. The API uses this schema for planning, translation, prompts, and source navigation. F1 and arXiv schema information is loaded from dataset profile JSON files. |

### Retrieval and iterative execution

| Module | Main interfaces | Responsibility |
| --- | --- | --- |
| `retrieval/embedding_strategies.py` | `EmbeddingStrategies` | Provides a LangChain-compatible embedding interface for SentenceTransformer, BGE v1.5, and BGE-M3 models. Selects CPU/CUDA, converts backend results to document/query vector lists, and honors offline/cache settings. The configured dataset selects the embedding model and strategy. |
| `retrieval/faiss_index_manager.py` | `FaissIndexManager`, `get_or_build()` | Loads a persisted FAISS vector store or builds one from cached source rows. Maintains row/table identity in document metadata and supports incremental batches, progress logging, checkpoint saving, and compatible checkpoint resumption. The API creates one manager per dataset and loads/builds it only when retrieval needs it. |
| `retrieval/rag_batching.py` | `count_tokens()`, `context_window()`, `retrieval_limits()`, `plan_batches()` | Determines context budgets, output/retry reserves, and progressive-retrieval stopping limits. Splits target and support rows into prompts that fit the selected provider while preserving target/support combinations. Uses a configured local tokenizer or a conservative UTF-8 byte estimate. Oversized individual inputs fail explicitly. |
| `pipelines/iterative_join_pipeline.py` | `run_iterative_join_pipeline()`, `IterativeJoinState`, `JoinEdge` | Chooses a table execution order and propagates selected join values and source-row references to later leaves. Calls a supplied leaf runner, records selected rows and bindings, and emits per-step events. Each table is completed once; the module neither runs the final SQL nor calls AP itself. |

Progressive FAISS search and validation of returned leaf rows currently live in
`api/app.py`. The retrieval modules provide the embedding/index and budget
mechanisms; the API combines them with prompts and model calls. Iterative
execution reuses the same retrieval and validation path with inherited bindings.

### LLM prompts and output contracts

| Module | Main interfaces | Responsibility |
| --- | --- | --- |
| `llm/prompt.py` | `required_leaf_columns()`, `build_leaf_prompt()`, `build_iterative_join_leaf_prompt()` | Builds source-backed extraction prompts with explicit output columns, row identities, and JSON rules. Ordinary RAG copies source values; pushdown prompts also describe local predicates. Iterative prompts include inherited constraints. Wildcard tasks request complete source rows rather than a guessed projection. |
| `llm/prompt_internal_knowledge.py` | `build_internal_knowledge_question()`, `build_internal_knowledge_prompt()`, `normalize_internal_result_id()` | Builds domain-specific questions and prompts for generated records. Excludes identifier-like fields from requested factual answers, preserves descriptive columns and filter values, and supplies synthetic IDs for generated rows. These IDs identify generated evidence; they do not establish original source identities. |
| `llm/templates.py` | `PROMPT_TEMPLATE`, `EXPLAIN_PROMPT_TEMPLATE`, `RETRY_SUFFIX` | Holds the general answer/provenance template, source-based natural-language explanation template, and JSON retry instructions. The API formats them with the query, source context, schema, and answer/provenance data for the corresponding request. |

The model HTTP implementations remain in `api/app.py`: the remote client sends
Bearer-authenticated OpenAI-compatible requests and can forward live model
deltas; the Ollama client uses `/api/generate`. Output is parsed and validated
before it becomes evidence. Provider failures, output limits, and invalid JSON
have separate handling paths so partial or malformed output is not silently
accepted as a completed result.

### Semantic matching and SQL rewriting

| Module | Main interfaces | Responsibility |
| --- | --- | --- |
| `matching/semantic_join_pipeline.py` | `validate_semantic_query()`, `prepare_semantic_joins()` | Validates supported query shapes, identifies joins that need semantic bridges, and distinguishes identifier fields from descriptive evidence. Builds relationship definitions from schema metadata, prepares matching context, stages mapping CSVs, and rewrites supported joins through those mappings. Trusted source-backed joins are retained. Completed mappings are published without overwriting source CSVs; SQL execution stays with AP. |
| `matching/semantic_block_matching.py` | `build_contextual_mapping()`, `build_sparse_block_mapping()`, `parse_sparse_block_decisions()` | Implements contextual matching over blocks of candidate rows. Splits blocks to fit context/output limits, validates explicit relationship decisions and row assessments, and records omissions, uncertainty, reasons, and coverage in audit data. Only accepted relationships are published as mapping rows. Explicit legacy row mode remains available. |
| `matching/semantic_matching.py` | `build_mapping()`, `resolve_matching_limits()`, decision/coverage validators | Supplies the row/pair matching path and shared utilities: CSV reading, context/output allocations, decision normalization, contradictory-reason rejection, block coverage validation, retries, probability-bearing mapping export, and assessment summaries. It also provides a standalone command-line matching interface. |
| `matching/semantic_match_prompt.py` | `build_match_prompt()`, `build_block_match_prompt()`, `with_matching_context()` | Builds pair/block relationship prompts from candidate records and relationship definitions. Separates candidate decision addresses from supporting context and distinguishes an accepted pair from an explicit assessment that a row has no supported partner. |

Matching produces evidence about relationships between rows. It does not
materialize query joins locally or establish that a generated record is a
verified source fact. `match` edges enter mapping CSVs; `uncertain`, `unmatch`,
and missing assessments remain distinguishable in diagnostics.

### Evidence export, AP integration, and result comparison

| Module | Main interfaces | Responsibility |
| --- | --- | --- |
| `explanation/json_to_csv.py` | `planner_result_to_csv_files()`, `source_backed_columns()`, `clean_bucket()` | Converts validated leaf outputs into per-table CSV evidence. Preserves source strings and row identities, collects columns known to come from sources, and attaches probability metadata. Empty leaves still retain an appropriate CSV header. Shared-bucket cleanup is performed within the API's serialized execution flow. |
| `explanation/row_probability.py` | `resolve_row_probabilities()`, `valid_probability()`, `protect_probability_projection()` | Resolves row probabilities from source, retrieval, or generation annotations and merges duplicate identities conservatively. Invalid/unknown probabilities disable probability computation for the request. Expands wildcard projections against data columns so added probability metadata does not leak into answers. AP evaluates the final provenance probabilities. |
| `explanation/create_ap_template.py` | `build_ap_csv_template()` | Creates the analytical-pattern graph containing SQL, a CSV set, file references, and optional per-file probability columns. Uses `s3:/<filename>` references to files already staged in the shared bucket. It constructs the request payload; it does not upload data or execute SQL. |
| `explanation/explanation_client.py` | `ExplanationClient`, `normalize_csv_table_references()` | Normalizes CSV table references while preserving SQL aliases, submits the AP graph, and handles immediate results or asynchronous task polling. Enforces accepted HTTP/status values and polling deadlines, records the submitted payload, and reports task IDs on timeout. |
| `explanation/explanation_pipeline.py` | `run_planner_first_explanation_pipeline()`, `render_explanation_markdown()` | Combines bucket cleanup, CSV export, probability metadata, AP submission, timing, and Markdown rendering for the full explanation path. Browser execution also uses API-level orchestration to add semantic mappings, reference comparison, streaming events, and source annotations. |
| `explanation/result_comparison.py` | `compare_answers()` | Compares complete typed result values and duplicate counts, ignoring row order and provenance metadata. Reports shared, missing, and extra rows for selected execution versus the SQL reference. Values such as a number and its string representation remain different. |

The final handoff connects these modules in this order:

1. `nl_to_sql` resolves input; `planner` creates table tasks; `pipeline_recommender`
   supplies source-based defaults.
2. The API prepares source rows, RAG extractions, or generated records for each
   task, using retrieval budgets and prompts as needed.
3. `json_to_csv` exports the evidence and `row_probability` determines whether
   AP can compute probabilities. Matching modules add mapping CSVs and rewrite
   the SQL when generated relationships require it.
4. `create_ap_template` and `explanation_client` submit the staged evidence to
   AP and collect the result.
5. The API attaches provenance/source annotations and `result_comparison`
   compares the selected answer with the separately executed SQL reference.

## Browser modules

The UI uses plain HTML, CSS, and JavaScript served by FastAPI; there is no
separate frontend build step.

| Files under `ui/` | Responsibility |
| --- | --- |
| `index.html`, `styles.css` | Technical workspace layout and presentation, including planning, leaf choices, prompts, evidence, execution diagnostics, and result inspection. |
| `app.js` | Shared controller for input resolution, plan generation, recommendations, overrides, unavailable-source controls, streamed run events, saved comparisons, provenance rendering, and source links. Both browser views use this controller. |
| `demo.html`, `demo.css` | Simplified layout and presentation of the same planning/execution workflow, using the shared `app.js` controller. |
| `demo.js` | Placeholder identifying the shared-controller approach; currently contains no separate execution logic. |
| `source.html`, `source.js` | Source-table browser that requests paginated tuples from `/ui/data/source-table` and can focus on a selected original row ID. |

## Datasets and local maintenance tools

Source files live under `datasets/`; generated indexes and document exports live
under `artifacts/indexes/`. Dataset names in API requests remain independent of
these filesystem paths.

| Dataset | Source and schema | Runtime/indexing use |
| --- | --- | --- |
| TPCH (`tpch`) | `datasets/tpch/`; built-in schema in `datasets/tpch_schema_info.py` inside the Python package | Gateway dataset; default index `artifacts/indexes/tpch`, using the configured SentenceTransformer model by default. |
| Formula 1 (`relf1`) | `datasets/relf1/`, including `schema_profile_relf1.json` | Gateway dataset; default BGE-M3 index `artifacts/indexes/relf1_rows_bge_m3_semantic_join`. |
| arXiv (`rel_arxiv`) | `datasets/relarxiv/`, including `schema_profile_relarxiv.json` | Gateway dataset; default BGE-M3 index `artifacts/indexes/relarxiv_bge_m3_is`. Large CSVs are regenerated or supplied separately. |
| Wikidata Movies | `datasets/wikidata_movies/csv/` and `metadata/schema.json` | Download, document preparation, and indexing workflow; not currently registered as a gateway dataset. |
| Stack | `datasets/relstack/`, including `schema_profile_relstack.json` | RelBench export and indexing workflow; not currently registered as a gateway dataset. |

TPCH/F1 CSVs carry stable `<table>_rownum` identifiers. The arXiv loader also
supports its dataset-specific source identity conventions. These identities
must stay consistent with the metadata stored in a reused FAISS index.

### Data preparation scripts

| Script | Responsibility |
| --- | --- |
| `scripts/data/relbench_data.py` | Exports a RelBench database to CSV and writes its declared primary/foreign-key schema profile. Supports arXiv and Stack through `--dataset`; requires the optional `relbench` dependency and access to uncached source data. |
| `scripts/data/schema_extractor.py` | Inspects CSV columns and values to build a schema profile, including primary-key candidates and candidate foreign keys. Use it when source data does not supply a declared relational schema; inferred candidates require review. |
| `scripts/data/download_wikidata_movies.py` | Downloads movie/entity/relationship data from Wikidata and produces relational CSVs and metadata. Exposes year range, movie limits, request pacing, retries, caching, and output-directory options. |
| `scripts/data/prepare_wikidata_movies_documents.py` | Validates CSV keys and declared relationships, then exports one semantic-join JSONL document per row. Uses only the standard library, preserves original string values in metadata, and does not index raw download candidates or cached responses. |

For example, from the repository root:

```bash
.venv/bin/python -m pip install relbench
.venv/bin/python scripts/data/relbench_data.py --dataset rel-arxiv
.venv/bin/python scripts/data/relbench_data.py --dataset rel-stack
.venv/bin/python scripts/data/schema_extractor.py --help
.venv/bin/python scripts/data/download_wikidata_movies.py --help
.venv/bin/python scripts/data/prepare_wikidata_movies_documents.py
```

### Index builders

| Script | Responsibility |
| --- | --- |
| `scripts/indexing/build_faiss_index.py` | Builds the TPCH-style row index with the same `EmbeddingStrategies` and `FaissIndexManager` used by lazy gateway indexing. Accepts source/index paths, model/strategy/device settings, table restrictions, logging, and checkpoint options. |
| `scripts/indexing/build_row_index.py` | Turns relational CSVs and a schema profile into row documents containing searchable text, source identities, complete values, and linked-row metadata. Supports `rich` and compact `semantic-join` text; `--documents-only` separates document preparation from embedding. |
| `scripts/indexing/build_row_faiss_index.py` | Embeds completed JSONL documents using normalized dense embeddings and saves a LangChain FAISS store. Supports CPU/CUDA model encoding, encoding/index batch sizes, checkpoints, and resumption. FAISS itself uses the CPU implementation. |
| `scripts/indexing/build_rows.sh` | Local F1 wrapper that activates an available environment, prepares `rich` row documents, and rebuilds the separate `relf1_rows_bge_m3` index. Accepts `ROW_*`, `FAISS_*`, and `VENV_DIR` overrides; it passes `--no-resume`. |

Install the full application dependencies or use `requirements-index.txt` with
a suitable PyTorch installation for indexing. If installing only the indexing
requirements, also install the local package with `pip install --no-deps -e .`
so tools can import its shared embedding/index modules.

Build the TPCH runtime index:

```bash
.venv/bin/python scripts/indexing/build_faiss_index.py \
  --csv-dir datasets/tpch --index-folder artifacts/indexes/tpch
```

Build the F1 semantic-join index in two steps:

```bash
.venv/bin/python scripts/indexing/build_row_index.py \
  --csv_dir datasets/relf1 \
  --schema_profile datasets/relf1/schema_profile_relf1.json \
  --documents_out artifacts/indexes/relf1_rows_bge_m3_semantic_join/documents.jsonl \
  --textualization-strategy semantic-join --documents-only

.venv/bin/python scripts/indexing/build_row_faiss_index.py \
  --documents artifacts/indexes/relf1_rows_bge_m3_semantic_join/documents.jsonl \
  --index-folder artifacts/indexes/relf1_rows_bge_m3_semantic_join \
  --checkpoint-folder artifacts/indexes/relf1_rows_bge_m3_semantic_join.checkpoint \
  --embedding-model BAAI/bge-m3 --device cpu
```

For arXiv or Stack, use the corresponding source/schema paths from the table
above and choose a separate output/checkpoint directory. Wikidata's document
exporter writes to
`artifacts/indexes/wikidata_movies_rows_bge_m3_semantic_join/row_documents_wikidata_movies.jsonl`;
pass that file to the same row FAISS builder for embedding.

Use `--device cuda` for GPU model encoding. Keep `index.faiss` and `index.pkl`
together, and restart the gateway after replacing an index to clear cached
state. The row FAISS builder resumes checkpoints by default; keep sources,
document text, and model settings unchanged while resuming. Use fresh output
and checkpoint directories after changes. The removed cluster launchers' source
fingerprint and final vector-count checks are not part of these local commands.

### Diagnostics and startup

| Script | Responsibility |
| --- | --- |
| `scripts/diagnostics/query_row_documents.py` | Performs a quick lexical search over exported row-document JSONL, with table filters and preview limits. Useful for inspecting document text and metadata independently of dense retrieval. |
| `scripts/diagnostics/visualize_emb.py` | Loads saved FAISS vectors, samples records, and produces PCA/t-SNE plots grouped by table/source. Requires optional plotting dependencies such as `matplotlib` and `scikit-learn`; it does not rebuild embeddings. |
| `scripts/diagnostics/ap_request.py` | Prepares or submits small AP HTTP requests for SQL quoting, numeric casts, DISTINCT, and probability diagnostics, saving request/response artifacts. Use `--prepare-only` to inspect a request without contacting AP. |
| `scripts/start.sh` | Waits for Ollama's API, changes to the repository root, and replaces itself with Uvicorn serving `gateway_provenance.api.app:app`. Docker and Compose invoke it through Bash so a read-only host mount does not require the script's execute bit. |

Each Python maintenance script exposes `--help`. Existing container-owned
indexes, logs, or bucket directories may be accessible through symlinks under
`artifacts/`; Compose resolves these paths when mounting each directory.

## Verification

With project dependencies installed in `.venv`, run from the repository root:

```bash
.venv/bin/python -m unittest discover -s tests -t .
```

Run the shared UI controller checks with GJS:

```bash
for test in tests/ui/*.js; do gjs "$test" || exit; done
```

`tests/integration/explanation_probability_smoke.py` requires the AP service's
Python dependencies and database; it is separate from the offline suite.

With full gateway dependencies and the `test` extra installed, run
`.venv/bin/python -m unittest tests.integration.gateway_smoke` to check package
startup, UI assets, planning, and source browsing without model or AP requests.

These tests use local fixtures and mocked service/model calls. Some semantic SQL
rewrite tests use SQLite only as a test fixture; production SQL execution uses
AP. They do not establish live model quality, running AP behavior, or deployment
health. Use a small live SQL-table query to verify AP execution, then check
model-backed pipelines separately with the configured provider and credentials.
