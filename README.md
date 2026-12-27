# Bug Hunter

Bug Hunter studies how well AI can find logic mistakes in Python. It asks a model to suggest a specific input and the correct answer, then checks the claim in Docker. You can also try the ticket counter without an AI account.

## Ask the AI to investigate

Install Python 3.11+, uv and a Linux Docker engine. Configure a model as described under **AI setup** below. For a slow local model, increase `BUGHUNTER_BUDGET__MAX_SECONDS` in `.env`. The default is 120 seconds for the run.

```sh
uv sync --locked
docker build -f docker/Dockerfile.sandbox -t bughunter-sandbox:local docker
uv run bughunter run examples/tickets --function tickets.group_discount
```

This selects the function to inspect. The model chooses whether to flag it, the input to try and the expected answer. The test writer must use the same call and expected result. Bug Hunter checks the test structure before Docker runs it three times. It permits three rewrites of a broken test. A consistent failure is a likely bug, subject to whether the proposed rule is correct.

The CLI supports local Python projects and top-level synchronous functions with literal arguments and return values. The AI receives the selected code and the allowed context. Hosted providers receive that information over the network. The checkout stays unchanged.

## Review a repair

The command above defaults to `--dry-run`. Once a failure repeats three times, the sandbox records each existing pytest outcome on the untouched Python snapshot. Bug Hunter asks the model for the old and new lines, builds a unified diff and checks that only the target function's logic changed. Each proposal starts from the original snapshot. The new test must pass and every existing test must keep its previous outcome. A changed, missing or extra result rejects the repair. The model gets up to three attempts with feedback.

For the ticket demo, check that `confirmed` and `fixed` both equal 1. Model answers vary. The bundled mistake stays in place so you can repeat the experiment. A verified repair means the checks passed on a disposable copy. Review the proposed change before using it.

Open `.bughunter/runs/<run_id>/report.md` for links to the pull request preview, saved beside `fix.diff` and the regression test. The JSON report, SQLite records and JSONL events include the repair results. Each function has its own proposal. Runs with verification disabled skip repairs altogether.

The sandbox copies Python files only. The original tests must run with the dependencies in the sandbox image. Missing dependencies, an empty test suite or collection errors stop the run. A patch must replace one contiguous block of at most 40 lines inside the selected function. Keep the run directory private because it contains code and test data.

### Optional publishing

Only use this with a local copy of **your own GitHub fork**. Set `BUGHUNTER_GITHUB_TOKEN` in the environment or an ignored `.env` file. The token must be able to read the repository, write contents and create pull requests. Then explicitly request publishing.

```sh
uv run bughunter run ./local-copy --function module.function --publish --fork LOGIN/REPOSITORY
```

Bug Hunter checks the authenticated owner, fork status and Python files on the default branch. The fork must contain the same regular, non-executable Python files as the local snapshot, with UTF-8 and LF line endings. It shows the proposal and asks for approval before writing. One branch and one commit contain both the repair and its test. The pull request targets the fork's own default branch. No automatic merge occurs.

The approval prompt defaults to on. Setting `BUGHUNTER_PULL__REQUIRE_APPROVAL=false` explicitly opts out of the prompt for `--publish`. A normal dry run never contacts GitHub. Resume interrupted publishing with the same options and run ID to reuse a matching branch or pull request.

### Run options

- Omit `--function` to check up to three functions. Set `--top-k` to change the number. The default `--selection risk_ranked` checks higher scores first. Use `--selection random` for seeded sampling.
- Add `--skeptic` for a second model call that challenges each guess using the same allowed clues. Rejected guesses stop before test generation. The default is off. See the recorded decision in the hypothesis event.
- Choose `--grounding none`, `type_hints`, `docstring` or `docstring_and_tests` to control the evidence. The last option is the default.
- Use `--no-verify` to collect ideas without test generation or Docker. Those ideas are labeled `unverified`.
- Add `--resume RUN_ID` to the original command after an interruption. Use the same source and settings. Each run saves its steps and usage under `.bughunter/runs/RUN_ID/`. Completed functions are skipped on resume. Unfinished calls retain their estimated charges.

Read `report.md` for the summary or `events.jsonl` for individual claims and tests. The model can return no proposal. Only matching, repeated assertion failures contribute to the reproduced count. A repair must also pass the new test and preserve the original suite's outcomes.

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

## Check one suspected mistake

The ticket counter promises a discount for ten people. Phase 2 can check that promise using the hand-written test in `examples/check_discount.py`. Start a local Docker engine with Linux containers, then run these commands from the project folder.

```sh
docker build -f docker/Dockerfile.sandbox -t bughunter-sandbox:local docker
uv run bughunter verify examples/tickets examples/check_discount.py --expect "group_discount(10) is True"
```

The expected result is `likely_bug`. The check asks for a discount for exactly ten people. The program returns false on all three attempts. To try another rule, supply a file with a single top-level pytest function ending in one assertion. Pass its expression after `--expect`. Bug Hunter compares the expression and the failing line. A person still chooses which behavior is correct.

| Result | Meaning |
| --- | --- |
| `likely_bug` | The chosen assertion failed the same way three times. |
| `refuted` | The assertion passed three times. |
| `broken_test` | The check needs correction, for example a missing import or wrong argument. |
| `flaky` | Outcomes differed across attempts. |
| `timeout` | A run hit the time limit and needs review. |
| `review` | The evidence was inconclusive or the failure came from elsewhere. |

Each attempt gets a new non-root container with networking disabled, one CPU, 512 MiB of memory, a read-only copy of the Python files and 64 MiB of temporary storage. The default limit is ten seconds per test. Change it with `--timeout` in seconds. The sandbox image includes pytest and its JSON reporter. Projects requiring other dependencies need an image that includes them.

The command returns the verdict and the evidence for each attempt, including the exit code, elapsed time, up to 64 KiB each of standard output and error, and a pytest report up to 1 MiB when available. The local run log stores labels, timings and status codes. Raw test output stays out of the log because it may contain project data.

### Where results go

Each analysis, mutation or model check writes a run ID and events to `.bughunter/runs.sqlite3` and `.bughunter/runs/<run_id>/events.jsonl`. A mutation run also writes `manifest.json` with the source fingerprint, Git revision when available, seed, edits and tests that caught them. Repeat with the same source, seed and options to reproduce the selection. The Python helper `case_files(project, case)` builds the input for a future AI trial and withholds whole test files that reveal the answer. Keep the manifest for scoring.

The logging API accepts labeled hypothesis outcomes for future experiments. `bughunter.analysis.metrics.by_arm` groups those records by experiment settings and computes precision, recall and cost. An unchanged comparison function can still contain a pre-existing mistake.

## AI setup

Install Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). Copy `.env.example` to `.env` and set `BUGHUNTER_LLM__MODEL` to a structured-output-capable model you have access to. The default provider is local Ollama. Start Ollama and install your chosen model before the smoke check.

```sh
uv sync --locked
uv run bughunter check-config
uv run bughunter llm-smoke "What is an off-by-one error?"
```

The CLI accepts `--config /path/to/settings.toml`. Precedence is process environment, then `.env`, then TOML, then defaults. TOML sections are `[llm]`, `[llm.pricing]`, `[budget]`, and `[experiment]`. Set `cache_path` at the top level to override the default `.bughunter/llm-cache.sqlite3`.

The experiment settings accept `grounding` (`none`, `type_hints`, `docstring`, `docstring_and_tests`), `verification` and `skeptic` (true or false), `target_selection` (`risk_ranked` or `random`), and an integer `seed`.

## Choosing functions

For ranked searches with several candidates, the score starts with Radon complexity. Each boundary comparison and arithmetic subscript adds one point. Up to four more points reflect the fraction of executable lines missed by the suite, measured with coverage.py inside Docker. File history adds 0.1 per commit (up to two points) and one per fix-related subject (up to five) among the latest 100 commits. These are heuristics. Missing data contributes no points. Unavailable coverage appears as null. Ties use the function ID. Inspect the selection event for the inputs and chosen order. A resumed hunt keeps its original selection.

## Comparing settings

The bundled [experiment.yaml](experiment.yaml) compares verification off and on. Each setting sees 20 park rules twice, once with a deliberate boundary mistake and once unchanged. The 80 cases share **one** budget. Evaluation never publishes changes.

Rebuild both images after updating. To run the scripted check without a model or credentials, use these commands from the project root in PowerShell.

```powershell
uv sync --locked
docker build -f docker/Dockerfile.sandbox -t bughunter-sandbox:local docker
docker build -f docker/Dockerfile.mutation -t bughunter-mutation:local docker
$env:BUGHUNTER_TEST_DOCKER="1"
uv run pytest -vs tests/test_evaluation.py::test_docker_pilot
```

The test feeds scripted responses to the CLI and runs actual tests in Docker. Its purpose is to check the scoring math, including false alarms and missed bugs. It cannot establish how well a model performs.

For a **live** evaluation, configure your model as above and review your budget first. The default ten calls will stop a full grid early. The following example raises the limits for a local model and keeps the default zero-dollar cap.

```powershell
$env:BUGHUNTER_BUDGET__MAX_CALLS="400"
$env:BUGHUNTER_BUDGET__MAX_TOKENS="500000"
$env:BUGHUNTER_BUDGET__MAX_SECONDS="14400"
uv run bughunter eval --config experiment.yaml
uv run bughunter report RUN_ID
```

- Paths in the YAML are relative to that file. Add `manifest: path/to/manifest.json` to reuse a trusted, matching mutation run. Otherwise the evaluation runs mutation testing in Docker first. Use `--settings path/to/model.toml` for separate model and budget settings.
- Each combination of the `grounding`, `verification`, `selection` and `skeptic` lists runs `repeats` times. The seed advances per repeat. Cache entries are separate for each arm and seed. Replaying identical requests can reduce billed cost to zero. A deterministic model may give identical answers across repeats.
- The first caught mutation per eligible function is paired with its original. Both hide the files containing the tests that caught the mistake. Repairs are checked against the original full suite. Controls assume the original behavior is correct.
- A verified arm raises an alert only for a repeated failure. An unverified arm raises an alert for any surviving hypothesis. Afterward a separate scorer checks the claimed input on the original and changed functions in Docker. Its results never go back to the agent. A correct alert must distinguish the two versions in the intended direction. Equivalent behavior means the input did not distinguish them.
- Precision divides correct alerts by all alerts. Recall divides correct alerts by the selected mutations. A wrong claim on a changed function counts as a false alarm and a miss. Fix success uses correctly identified, verified bugs. Cost per true positive divides billed model cost for completed cases by correct alerts.
- Look in `.bughunter/runs/RUN_ID/` for `results.csv`, `report.md`, `report.json` and `precision.svg`. The reports include failures and 95% percentile intervals from resampling whole functions with their controls and repeats. Undefined ratios are omitted from the interval calculation. Small samples can give misleadingly narrow intervals. Partial runs are marked and contain completed cases only.
- In Python, `bughunter.analysis.results.evaluation_by_arm(database, run_id)` reads one grid from the SQLite database. The older `bughunter.analysis.metrics.by_arm(database)` pools runs across the three primary settings, including both skeptic modes.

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

The unit tests use mock HTTP transports and temporary databases. Set `BUGHUNTER_TEST_DOCKER=1` after building both images to include the live Docker checks. GitHub Actions runs them on Python 3.13.
