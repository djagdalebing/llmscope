"""Cost computation against hand-computed values."""

from __future__ import annotations

import pytest

from llmscope.costs import (
    CHARS_PER_TOKEN,
    PRICING,
    compute_cost,
    estimate_tokens,
    resolve_pricing,
)


def test_cost_hand_computed_sonnet() -> None:
    # claude-sonnet-4-5: $3/M input, $15/M output.
    # 1200 input tokens -> 1200 * 3 / 1e6  = $0.0036
    #  400 output tokens ->  400 * 15 / 1e6 = $0.0060  => total $0.0096
    cost = compute_cost("claude-sonnet-4-5", 1200, 400)
    assert cost is not None
    assert cost.input_cost_usd == pytest.approx(0.0036)
    assert cost.output_cost_usd == pytest.approx(0.0060)
    assert cost.total_usd == pytest.approx(0.0096)
    assert cost.estimated is False


def test_cost_hand_computed_gpt4o_mini() -> None:
    # gpt-4o-mini: $0.15/M input, $0.60/M output.
    # 1,000,000 input -> $0.15 ; 500,000 output -> $0.30 ; total $0.45
    cost = compute_cost("gpt-4o-mini", 1_000_000, 500_000)
    assert cost is not None
    assert cost.total_usd == pytest.approx(0.45)


def test_dated_model_id_resolves_by_longest_prefix() -> None:
    # Must pick claude-sonnet-4-5, not the shorter claude-sonnet-4 prefix.
    assert resolve_pricing("claude-sonnet-4-5-20250929") == PRICING["claude-sonnet-4-5"]
    assert resolve_pricing("claude-sonnet-4-20250514") == PRICING["claude-sonnet-4"]
    assert resolve_pricing("gpt-4.1-mini-2025-04-14") == PRICING["gpt-4.1-mini"]


def test_unknown_model_returns_none() -> None:
    assert resolve_pricing("palm-2") is None
    assert compute_cost("palm-2", 100, 100) is None


def test_estimate_tokens_heuristic() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("hi") == 1  # minimum 1 for non-empty
    text = "x" * 400
    assert estimate_tokens(text) == round(400 / CHARS_PER_TOKEN) == 100


def test_missing_usage_falls_back_to_estimator() -> None:
    prompt = "p" * 400  # ~100 tokens
    completion = "c" * 200  # ~50 tokens
    cost = compute_cost("claude-haiku-4-5", None, None, prompt=prompt, completion=completion)
    assert cost is not None
    assert cost.estimated is True
    assert cost.input_tokens == 100
    assert cost.output_tokens == 50
    # haiku 4.5: $1/M in, $5/M out -> 100/1e6 + 50*5/1e6 = 0.0001 + 0.00025
    assert cost.total_usd == pytest.approx(0.00035)


def test_partial_usage_still_flagged_estimated() -> None:
    cost = compute_cost("gpt-4o", 500, None, completion="word " * 40)
    assert cost is not None
    assert cost.estimated is True
    assert cost.input_tokens == 500
    assert cost.output_tokens == estimate_tokens("word " * 40)


def test_pricing_table_shape() -> None:
    for model, (input_rate, output_rate) in PRICING.items():
        assert input_rate > 0 and output_rate > 0, model
        assert output_rate >= input_rate, f"{model}: output should cost >= input"
