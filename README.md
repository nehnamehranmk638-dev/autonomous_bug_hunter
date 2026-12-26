# Bug Hunter

Bug Hunter studies how well AI can find logic mistakes in Python. Phase 1 reads a project and makes practice problems from small changes that its own tests catch. You can try the ticket counter without an AI account.

## Try the ticket counter

With Python 3.11+ and [uv](https://docs.astral.sh/uv/) installed, run these commands from the project folder.

```sh
uv sync --locked
uv run bughunter analyze examples/tickets
```

The ticket counter lets children under five ride free. Look for `rides_free` in the output. It shows the rule, the function that uses it, and the tests that check it. The analyzer reads Python files without importing them. It follows direct calls, common import aliases and simple method calls. It can miss calls chosen at runtime.

To try deliberate mistakes, start a local Docker engine with Linux containers and run the following.

```sh
docker build -f docker/Dockerfile.mutation -t bughunter-mutation:local docker
uv run bughunter mutate examples/tickets --seed 7
```

Bug Hunter first checks the original tests. It then changes one rule at a time in a temporary copy. For example, a change from `age < 5` to `age <= 5` gives five-year-olds a free ride. The fifth-birthday test catches it. The demo also has a known mistake that the existing tests miss. A group of exactly ten should receive a discount.

Each trial runs inside a fresh container with networking disabled, read-only source, a temporary writable directory and a 30-second limit. This first runner copies Python files only and supports projects that run with the standard library and the pytest packages in the image. The original suite must have a passing test and no failures. Only a previously passing test that fails during its test body can qualify a change. Use `--limit 5` to try five changes or `--controls 2` to sample up to two original functions for comparison.

### Where results go

Each analysis, mutation or model check writes a run ID and events to `.bughunter/runs.sqlite3` and `.bughunter/runs/<run_id>/events.jsonl`. A mutation run also writes `manifest.json` with the source fingerprint, Git revision when available, seed, edits and tests that caught them. Repeat with the same source, seed and options to reproduce the selection. The Python helper `case_files(project, case)` builds the input for a future AI trial and withholds whole test files that reveal the answer. Keep the manifest for scoring.

The logging API accepts labeled hypothesis outcomes for future experiments. `bughunter.analysis.metrics.by_arm` groups those records by experiment settings and computes precision, recall and cost. An unchanged comparison function can still contain a pre-existing mistake.

## Optional AI setup

Install Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). Copy `.env.example` to `.env` and set `BUGHUNTER_LLM__MODEL` to a structured-output-capable model you have access to. The default provider is local Ollama. Start Ollama and install your chosen model before the smoke check.

```sh
uv sync --locked
uv run bughunter check-config
uv run bughunter llm-smoke "What is an off-by-one error?"
```

The CLI accepts `--config /path/to/settings.toml`. Precedence is process environment, then `.env`, then TOML, then defaults. TOML sections are `[llm]`, `[llm.pricing]`, `[budget]`, and `[experiment]`. Set `cache_path` at the top level to override the default `.bughunter/llm-cache.sqlite3`.

The experiment settings accept `grounding` (`none`, `type_hints`, `docstring`, `docstring_and_tests`), `verification` (true or false), `target_selection` (`risk_ranked` or `random`), and an integer `seed`.

## Providers and budgets

| Provider | Setup |
| --- | --- |
| `ollama` | Defaults to `http://127.0.0.1:11434`. Set a model available on your local Ollama server. |
| `gemini` | Set `GEMINI_API_KEY` and a model supporting Gemini structured output. |
| `openai` | Set `OPENAI_API_KEY` for OpenAI. For another Chat Completions endpoint, set `BUGHUNTER_LLM__BASE_URL` to its API root and supply a key if required. The endpoint must support `response_format=json_schema` and report token usage. Use `BUGHUNTER_LLM__OPENAI_TOKEN_LIMIT_FIELD=max_tokens` with endpoints that require that field. |

Hosted providers require explicit input and output prices in USD per million tokens, including zero for a confirmed free tier. The default dollar ceiling is zero. For paid use, set `BUGHUNTER_BUDGET__MAX_USD` and accurate prices before running the smoke check. Store API keys in the environment or the ignored `.env` file.

The client reserves a conservative input-token estimate and the full configured output allowance before each API call. It replaces the reservation with provider-reported usage and retains it if usage is unavailable. The wall-clock deadline bounds the client request. Provider-side accounting or work that continues after a timeout can differ from the local report. The client retries invalid model JSON up to twice within the same budget. Validated responses are reused by request hash, including the provider, endpoint, model, prompt, schema, and generation settings. A cache hit makes no provider call.

## Development

```sh
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy src tests
uv run --locked pytest
```

The unit tests use mock HTTP transports and temporary databases. Set `BUGHUNTER_TEST_DOCKER=1` after building the image to include the live ticket test. GitHub Actions runs that check on Python 3.13.
