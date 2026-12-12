"""HTTP adapters for Ollama, Gemini, and OpenAI-compatible Chat Completions."""

from typing import Any
from urllib.parse import quote

import httpx
from pydantic import ValidationError

from bughunter.config import ProviderName, Settings
from bughunter.llm.budget import TokenUsage
from bughunter.llm.client import LLMClient, ProviderReply, ProviderRequest


def _usage(input_tokens: object, output_tokens: object) -> TokenUsage | None:
    try:
        return TokenUsage.model_validate(
            {"input_tokens": input_tokens, "output_tokens": output_tokens}
        )
    except ValidationError:
        return None


class OllamaClient(LLMClient):
    def _request(self, prompt: str, schema: dict[str, Any]) -> ProviderRequest:
        return ProviderRequest(
            url=f"{self._base_url('http://127.0.0.1:11434')}/api/chat",
            body={
                "model": self.settings.model,
                "messages": [{"role": "user", "content": prompt}],
                "format": schema,
                "stream": False,
                "options": {
                    "temperature": self.settings.temperature,
                    "num_predict": self.settings.max_output_tokens,
                },
            },
        )

    def _reply(self, data: dict[str, Any]) -> ProviderReply:
        message = data.get("message")
        text = message.get("content") if isinstance(message, dict) else None
        return ProviderReply(
            text=text if isinstance(text, str) else None,
            usage=_usage(data.get("prompt_eval_count"), data.get("eval_count")),
        )


class GeminiClient(LLMClient):
    def _request(self, prompt: str, schema: dict[str, Any]) -> ProviderRequest:
        key = self._credentials.gemini_api_key
        assert key is not None
        base = self._base_url("https://generativelanguage.googleapis.com/v1beta")
        model = quote(self.settings.model.removeprefix("models/"), safe="")
        return ProviderRequest(
            url=f"{base}/models/{model}:generateContent",
            headers={"x-goog-api-key": key.get_secret_value()},
            body={
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": self.settings.temperature,
                    "maxOutputTokens": self.settings.max_output_tokens,
                    "responseMimeType": "application/json",
                    "responseJsonSchema": schema,
                },
            },
        )

    def _reply(self, data: dict[str, Any]) -> ProviderReply:
        usage = None
        metadata = data.get("usageMetadata")
        if isinstance(metadata, dict):
            prompt, total = metadata.get("promptTokenCount"), metadata.get("totalTokenCount")
            if type(prompt) is int and type(total) is int:
                # Total includes thinking tokens and any other generation tokens.
                usage = _usage(prompt, total - prompt)
        try:
            parts = data["candidates"][0]["content"]["parts"]
        except (KeyError, IndexError, TypeError):
            parts = []
        text = ""
        if isinstance(parts, list):
            text = "".join(
                part["text"]
                for part in parts
                if isinstance(part, dict)
                and isinstance(part.get("text"), str)
                and part.get("thought") is not True
            )
        return ProviderReply(text=text or None, usage=usage)


class OpenAIClient(LLMClient):
    def _request(self, prompt: str, schema: dict[str, Any]) -> ProviderRequest:
        key = self._credentials.openai_api_key
        headers = {"Authorization": f"Bearer {key.get_secret_value()}"} if key else {}
        return ProviderRequest(
            url=f"{self._base_url('https://api.openai.com/v1')}/chat/completions",
            headers=headers,
            body={
                "model": self.settings.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": self.settings.temperature,
                self.settings.openai_token_limit_field: self.settings.max_output_tokens,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "structured_output", "schema": schema},
                },
            },
        )

    def _reply(self, data: dict[str, Any]) -> ProviderReply:
        usage = None
        metadata = data.get("usage")
        if isinstance(metadata, dict):
            usage = _usage(metadata.get("prompt_tokens"), metadata.get("completion_tokens"))
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            text = None
        return ProviderReply(text=text if isinstance(text, str) else None, usage=usage)


CLIENTS: dict[ProviderName, type[LLMClient]] = {
    "ollama": OllamaClient,
    "gemini": GeminiClient,
    "openai": OpenAIClient,
}


def client_for(settings: Settings, http: httpx.AsyncClient) -> LLMClient:
    return CLIENTS[settings.llm.provider](settings, http)
