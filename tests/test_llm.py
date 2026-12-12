import asyncio
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from bughunter.config import Settings
from bughunter.llm import BudgetExceeded, LLMProviderError, StructuredOutputError, client_for
from bughunter.llm.budget import BudgetSnapshot
from bughunter.llm.client import Completion


class Answer(BaseModel):
    count: int


def settings_for(path: Path, **options: Any) -> Settings:
    settings: dict[str, Any] = {"llm": {"model": "fixture-model"}, "cache_path": path}
    settings.update(options)
    return Settings.model_validate(settings)


def ollama_response(text: str) -> httpx.Response:
    return httpx.Response(
        200, json={"message": {"content": text}, "prompt_eval_count": 10, "eval_count": 5}
    )


def complete(
    settings: Settings, handler: Callable[[httpx.Request], httpx.Response]
) -> tuple[Completion[Answer], BudgetSnapshot]:
    async def run() -> tuple[Completion[Answer], BudgetSnapshot]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = client_for(settings, http)
            completion = await client.generate("How many?", Answer)
            return completion, client.budget.snapshot()

    return asyncio.run(run())


def test_ollama_retries_invalid_responses_and_reuses_validated_cache(tmp_path: Path) -> None:
    requests: list[dict[str, Any]] = []
    replies = iter(["not JSON", '{"count":"3"}', '{"count":3}'])

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == "http://127.0.0.1:11434/api/chat"
        requests.append(json.loads(request.content))
        return ollama_response(next(replies))

    cache_path = tmp_path / "cache.sqlite3"
    completion, budget = complete(settings_for(cache_path), handler)
    assert completion.value.count == 3
    assert completion.cache_hit is False
    assert budget.calls == 3
    assert budget.tokens == 45
    assert requests[0]["format"] == Answer.model_json_schema()
    assert requests[0]["options"]["num_predict"] == 512
    assert "previous response was invalid" in requests[1]["messages"][0]["content"]

    cached, cached_budget = complete(settings_for(cache_path), handler)
    assert cached.value == completion.value
    assert cached.cache_hit
    assert cached_budget.calls == cached_budget.tokens == 0
    assert len(requests) == 3


def test_gemini_uses_schema_and_accounts_for_thinking_tokens(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1beta/models/fixture-model:generateContent"
        assert request.url.query == b""
        assert request.headers["x-goog-api-key"] == "gemini-key-fixture"
        config = json.loads(request.content)["generationConfig"]
        assert config["responseJsonSchema"] == Answer.model_json_schema()
        assert config["responseMimeType"] == "application/json"
        assert config["maxOutputTokens"] == 64
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": "hidden", "thought": True}, {"text": '{"count":2}'}]
                        }
                    }
                ],
                "usageMetadata": {"promptTokenCount": 10, "totalTokenCount": 27},
            },
        )

    settings = settings_for(
        tmp_path / "cache.sqlite3",
        llm={
            "provider": "gemini",
            "model": "models/fixture-model",
            "max_output_tokens": 64,
            "pricing": {"input_usd_per_million": 0, "output_usd_per_million": 0},
        },
        GEMINI_API_KEY="gemini-key-fixture",
    )
    completion, budget = complete(settings, handler)
    assert completion.value.count == 2
    assert budget.tokens == 27


@pytest.mark.parametrize("limit_field", ["max_completion_tokens", "max_tokens"])
def test_openai_compatible_uses_configured_api_root_and_limit(
    tmp_path: Path, limit_field: str
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == "https://test.invalid/v2/chat/completions"
        assert request.headers["authorization"] == "Bearer openai-key-fixture"
        body = json.loads(request.content)
        assert body[limit_field] == 120
        assert body["response_format"]["type"] == "json_schema"
        assert body["response_format"]["json_schema"]["schema"] == Answer.model_json_schema()
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"count":1}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 4},
            },
        )

    settings = settings_for(
        tmp_path / "cache.sqlite3",
        llm={
            "provider": "openai",
            "model": "fixture-model",
            "base_url": "https://test.invalid/v2/",
            "openai_token_limit_field": limit_field,
            "max_output_tokens": 120,
            "pricing": {"input_usd_per_million": 0, "output_usd_per_million": 0},
        },
        OPENAI_API_KEY="openai-key-fixture",
    )
    completion, budget = complete(settings, handler)
    assert completion.value.count == 1
    assert budget.tokens == 14


def test_retry_stops_at_three_attempts_or_call_budget(tmp_path: Path) -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return ollama_response("{}")

    with pytest.raises(StructuredOutputError, match="3 attempts"):
        complete(settings_for(tmp_path / "cache.sqlite3"), handler)
    assert attempts == 3

    settings = settings_for(tmp_path / "cache.sqlite3", budget={"max_calls": 1})
    with pytest.raises(BudgetExceeded, match="calls"):
        complete(settings, handler)
    assert attempts == 4


def test_unknown_usage_keeps_reservation_and_response_is_not_cached(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"content": '{"count":3}'}})

    settings = settings_for(tmp_path / "cache.sqlite3")

    async def run() -> BudgetSnapshot:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = client_for(settings, http)
            with pytest.raises(LLMProviderError, match="token usage"):
                await client.generate("How many?", Answer)
            return client.budget.snapshot()

    budget = asyncio.run(run())
    assert budget.calls == 1
    assert budget.tokens > 512
    fresh, _ = complete(settings, lambda request: ollama_response('{"count":4}'))
    assert fresh.value.count == 4
    assert fresh.cache_hit is False


def test_wall_time_cancels_waiting_request(tmp_path: Path) -> None:
    cancelled = False

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal cancelled
        try:
            await asyncio.sleep(5)
        finally:
            cancelled = True
        return ollama_response('{"count":3}')

    async def run() -> None:
        settings = settings_for(tmp_path / "cache.sqlite3", budget={"max_seconds": 0.2})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = client_for(settings, http)
            with pytest.raises(BudgetExceeded, match="seconds"):
                await client.generate("How many?", Answer)
            assert client.budget.snapshot().calls == 1

    asyncio.run(run())
    assert cancelled
