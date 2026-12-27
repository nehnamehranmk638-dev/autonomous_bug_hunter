"""Provider-neutral structured completion with caching and run budgets."""

import asyncio
import json
from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

import httpx
from pydantic import BaseModel, Field, ValidationError

from bughunter.config import Settings
from bughunter.llm.budget import BudgetExceeded, BudgetGuard, TokenUsage
from bughunter.llm.cache import ResponseCache, cache_key

Output = TypeVar("Output", bound=BaseModel)
PARSE_ATTEMPTS = 3


class LLMProviderError(RuntimeError):
    """The provider request failed or its usage could not be verified."""


class StructuredOutputError(RuntimeError):
    """All responses in this completion failed schema validation."""


class Completion(BaseModel, Generic[Output]):
    value: Output
    cache_hit: bool


class ProviderRequest(BaseModel):
    url: str
    body: dict[str, Any]
    headers: dict[str, str] = Field(default_factory=dict, exclude=True, repr=False)


class ProviderReply(BaseModel):
    text: str | None
    usage: TokenUsage | None


class LLMClient(ABC):
    def __init__(
        self,
        settings: Settings,
        http: httpx.AsyncClient,
    ) -> None:
        self.settings = settings.llm
        self.budget = BudgetGuard(settings.budget, self.settings.pricing)
        self._cache = ResponseCache(settings.cache_path)
        self._http = http
        self._credentials = settings
        self.cache_namespace = ""

    def _base_url(self, default: str) -> str:
        return str(self.settings.base_url or default).rstrip("/")

    @abstractmethod
    def _request(self, prompt: str, schema: dict[str, Any]) -> ProviderRequest:
        raise NotImplementedError

    @abstractmethod
    def _reply(self, data: dict[str, Any]) -> ProviderReply:
        raise NotImplementedError

    async def generate(self, prompt: str, schema: type[Output]) -> Completion[Output]:
        self.budget.time_remaining()
        prompt = f"{prompt}\n\nReturn only JSON matching the supplied schema."
        json_schema = schema.model_json_schema()
        request = self._request(prompt, json_schema)
        key = cache_key(self.settings.provider, request.url, request.body)
        if self.cache_namespace:
            key = self.cache_namespace + "/" + key
        cached = self._cache.get(key)
        if cached is not None:
            try:
                value = schema.model_validate_json(cached, strict=True)
            except ValidationError:
                self._cache.discard(key, cached)
            else:
                self.budget.time_remaining()
                return Completion(value=value, cache_hit=True)

        for attempt in range(PARSE_ATTEMPTS):
            if attempt:
                request = self._request(
                    f"{prompt}\nThe previous response was invalid. Return a complete JSON value.",
                    json_schema,
                )
            reply = await self._send(request)
            if reply.text is None:
                continue
            try:
                value = schema.model_validate_json(reply.text, strict=True)
            except ValidationError:
                continue
            stored = self._cache.keep_first(key, reply.text)
            if stored != reply.text:
                value = schema.model_validate_json(stored, strict=True)
            self.budget.time_remaining()
            return Completion(value=value, cache_hit=False)

        raise StructuredOutputError(
            f"No response matched the schema after {PARSE_ATTEMPTS} attempts."
        )

    async def _send(self, request: ProviderRequest) -> ProviderReply:
        # Reserve for the whole UTF-8 request, including its schema, plus chat template overhead.
        input_allowance = len(json.dumps(request.body, ensure_ascii=False).encode("utf-8")) + 256
        allowance = TokenUsage(
            input_tokens=input_allowance, output_tokens=self.settings.max_output_tokens
        )
        timeout = self.budget.reserve(allowance)
        try:
            async with asyncio.timeout(timeout):
                response = await self._http.post(
                    request.url, json=request.body, headers=request.headers, timeout=None
                )
                response.raise_for_status()
                data = response.json()
        except TimeoutError:
            raise BudgetExceeded("seconds") from None
        except httpx.HTTPStatusError as error:
            raise LLMProviderError(
                f"Provider returned HTTP {error.response.status_code}."
            ) from None
        except (httpx.RequestError, ValueError):
            raise LLMProviderError("Provider did not return a readable response.") from None

        self.budget.time_remaining()
        if not isinstance(data, dict):
            raise LLMProviderError("Provider returned an invalid response envelope.")
        reply = self._reply(data)
        if reply.usage is None:
            raise LLMProviderError("Provider did not report valid token usage.")
        self.budget.reconcile(allowance, reply.usage)
        return reply
