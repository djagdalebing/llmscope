"""Provider wrappers (instrument_anthropic / instrument_openai) with stub SDKs.

The real anthropic/openai packages are not test dependencies; we install stub
modules into sys.modules so the import guard passes, then verify the wrappers
extract prompts, completions, usage, and stop reasons into llm spans.
"""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass, field
from typing import Any

import pytest

from llmscope.sdk import InMemoryExporter, LLMScopeClient, instrument_anthropic, instrument_openai
from llmscope.trace import Tracer


@pytest.fixture
def stub_provider_packages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "anthropic", types.ModuleType("anthropic"))
    monkeypatch.setitem(sys.modules, "openai", types.ModuleType("openai"))


# -- anthropic-shaped stubs ---------------------------------------------------


@dataclass
class _TextBlock:
    text: str


@dataclass
class _Usage:
    input_tokens: int
    output_tokens: int


@dataclass
class _AnthropicResponse:
    content: list[_TextBlock]
    usage: _Usage
    stop_reason: str = "end_turn"


class _AnthropicMessages:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> _AnthropicResponse:
        self.calls.append(kwargs)
        return _AnthropicResponse(
            content=[_TextBlock("Hello"), _TextBlock(" world.")],
            usage=_Usage(input_tokens=12, output_tokens=3),
        )


class _AnthropicClient:
    def __init__(self) -> None:
        self.messages = _AnthropicMessages()


def test_instrument_anthropic_records_span(
    stub_provider_packages: None, tracer: Tracer, exporter: InMemoryExporter
) -> None:
    client = _AnthropicClient()
    scope = LLMScopeClient(tracer=tracer)
    instrument_anthropic(client, scope=scope)

    with tracer.trace("root"):
        response = client.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=100,
            messages=[{"role": "user", "content": "Say hello"}],
        )

    assert response.stop_reason == "end_turn"
    llm = next(s for s in exporter.traces[0].spans if s.kind == "llm")
    assert llm.name == "anthropic.messages.create"
    assert llm.attributes["model"] == "claude-sonnet-4-5"
    assert llm.attributes["prompt"] == "Say hello"
    assert llm.attributes["completion"] == "Hello world."
    assert llm.attributes["input_tokens"] == 12
    assert llm.attributes["output_tokens"] == 3
    # sonnet 4.5: 12 * $3/M + 3 * $15/M
    assert llm.attributes["cost_usd"] == pytest.approx(12 * 3e-6 + 3 * 15e-6, abs=1e-7)


# -- openai-shaped stubs ------------------------------------------------------


@dataclass
class _OpenAIMessage:
    content: str


@dataclass
class _Choice:
    message: _OpenAIMessage
    finish_reason: str = "stop"


@dataclass
class _OpenAIUsage:
    prompt_tokens: int
    completion_tokens: int


@dataclass
class _OpenAIResponse:
    choices: list[_Choice]
    usage: _OpenAIUsage


class _Completions:
    def create(self, **kwargs: Any) -> _OpenAIResponse:
        return _OpenAIResponse(
            choices=[_Choice(message=_OpenAIMessage("The answer is 4."))],
            usage=_OpenAIUsage(prompt_tokens=20, completion_tokens=6),
        )


@dataclass
class _Chat:
    completions: _Completions = field(default_factory=_Completions)


class _OpenAIClient:
    def __init__(self) -> None:
        self.chat = _Chat()


def test_instrument_openai_records_span(
    stub_provider_packages: None, tracer: Tracer, exporter: InMemoryExporter
) -> None:
    client = _OpenAIClient()
    scope = LLMScopeClient(tracer=tracer)
    instrument_openai(client, scope=scope)

    with tracer.trace("root"):
        client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "2+2?"},
            ],
        )

    llm = next(s for s in exporter.traces[0].spans if s.kind == "llm")
    assert llm.name == "openai.chat.completions.create"
    assert llm.attributes["model"] == "gpt-4o-mini"
    assert llm.attributes["prompt"] == "be brief\n2+2?"
    assert llm.attributes["completion"] == "The answer is 4."
    assert llm.attributes["input_tokens"] == 20
    assert llm.attributes["output_tokens"] == 6
    assert llm.attributes["stop_reason"] == "stop"
