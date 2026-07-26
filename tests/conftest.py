"""Shared test fixtures — a fake Anthropic client so tests never call the real API."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable

import pytest

Responder = Callable[[dict[str, Any]], list["_Block"]]


@dataclass
class _Block:
    type: str
    text: str = ""
    thinking: str = ""


class FakeMessages:
    """Stands in for `client.messages`.

    Accepts either a fixed, ordered list of responses (fine for sequential
    single-threaded calls) or a `responder(kwargs) -> content` callable that
    computes a response from each request — required for code under test
    that issues concurrent calls, since a shared queue's pop order isn't
    guaranteed to match thread-scheduling order.
    """

    def __init__(self, responses: list[list[_Block]] | Responder | None = None):
        self._responder: Responder | None = responses if callable(responses) else None
        self._responses = list(responses) if not callable(responses) and responses else []
        self._lock = threading.Lock()
        self.calls: list[dict[str, Any]] = []
        self.count_tokens_calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> SimpleNamespace:
        with self._lock:
            self.calls.append(kwargs)
        if self._responder is not None:
            content = self._responder(kwargs)
        else:
            with self._lock:
                content = self._responses.pop(0) if self._responses else [_Block(type="text", text="default response")]
        # Deterministic fake usage so cost-tracking code paths are exercisable.
        output_chars = sum(len(b.text) + len(b.thinking) for b in content)
        usage = SimpleNamespace(input_tokens=100, output_tokens=max(1, output_chars // 4))
        return SimpleNamespace(content=content, usage=usage)

    def count_tokens(self, **kwargs: Any) -> SimpleNamespace:
        with self._lock:
            self.count_tokens_calls.append(kwargs)
        messages = kwargs.get("messages", [])
        system = kwargs.get("system", "") or ""
        total_chars = len(system) + sum(len(str(m.get("content", ""))) for m in messages)
        # Rough deterministic stand-in for a tokenizer: ~4 chars/token.
        return SimpleNamespace(input_tokens=max(1, total_chars // 4))


class FakeClient:
    def __init__(self, responses: list[list[_Block]] | Responder | None = None):
        self.messages = FakeMessages(responses)


def text_block(text: str) -> _Block:
    return _Block(type="text", text=text)


def thinking_block(thinking: str) -> _Block:
    return _Block(type="thinking", thinking=thinking)


def json_block(payload: dict[str, Any]) -> _Block:
    return _Block(type="text", text=json.dumps(payload))


@pytest.fixture
def fake_client_factory() -> Callable[[list[list[_Block]] | Responder | None], FakeClient]:
    return FakeClient
