# Bug Hunter

Bug Hunter is a research project for studying how expected-behavior context and execution-based verification affect the precision of Python logic-bug hypotheses. Phase 0 provides typed configuration, a structured LLM client, a persistent cache, and per-run budget accounting.

## Setup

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

The tests use mock HTTP transports and temporary databases. They require no model downloads, API credentials, or paid calls.
