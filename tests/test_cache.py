from pathlib import Path

from bughunter.llm.cache import ResponseCache, cache_key


def test_cache_key_is_canonical_and_scopes_requests() -> None:
    first = cache_key("ollama", "http://localhost", {"model": "example", "prompt": "a"})
    same = cache_key("ollama", "http://localhost", {"prompt": "a", "model": "example"})
    assert first == same
    assert first != cache_key("ollama", "http://localhost", {"model": "example", "prompt": "b"})
    assert first != cache_key("ollama", "http://elsewhere", {"model": "example", "prompt": "a"})
    assert first != cache_key("openai", "http://localhost", {"model": "example", "prompt": "a"})


def test_cache_persists_first_write_and_can_discard_stale_value(tmp_path: Path) -> None:
    path = tmp_path / "cache.sqlite3"
    cache = ResponseCache(path)
    assert cache.get("missing") is None
    assert cache.keep_first("key", '{"a":1}') == '{"a":1}'
    reopened = ResponseCache(path)
    assert reopened.keep_first("key", '{"a":2}') == '{"a":1}'
    reopened.discard("key", '{"a":2}')
    assert cache.get("key") == '{"a":1}'
    reopened.discard("key", '{"a":1}')
    assert cache.get("key") is None
