"""Token cost accounting.

Prices are USD per **1 million tokens**, split into input (prompt) and output
(completion) rates. The table below was last reviewed 2026-07 against the
public Anthropic and OpenAI pricing pages; prices change, so treat unknown or
stale models as "no cost data" rather than guessing.

When a provider does not report usage we fall back to a crude but documented
heuristic: ~4 characters per token for English text (the long-standing BPE
rule of thumb). Estimated counts are flagged so downstream consumers can tell
measured cost from estimated cost.
"""

from __future__ import annotations

from dataclasses import dataclass

# (input $/1M tokens, output $/1M tokens) — reviewed 2026-07.
PRICING: dict[str, tuple[float, float]] = {
    # Anthropic
    "claude-opus-4-5": (5.00, 25.00),
    "claude-opus-4-1": (15.00, 75.00),
    "claude-sonnet-4-5": (3.00, 15.00),
    "claude-sonnet-4": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-3-5-haiku": (0.80, 4.00),
    # OpenAI
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "o3": (2.00, 8.00),
    "o4-mini": (1.10, 4.40),
}

CHARS_PER_TOKEN = 4.0


@dataclass(frozen=True)
class CostBreakdown:
    model: str
    input_tokens: int
    output_tokens: int
    input_cost_usd: float
    output_cost_usd: float
    estimated: bool

    @property
    def total_usd(self) -> float:
        return self.input_cost_usd + self.output_cost_usd


def resolve_pricing(model: str) -> tuple[float, float] | None:
    """Look up pricing, tolerating dated model ids like claude-sonnet-4-5-20250929."""
    if model in PRICING:
        return PRICING[model]
    # Longest-prefix match so "claude-sonnet-4-5-20250929" resolves to
    # "claude-sonnet-4-5" and not "claude-sonnet-4".
    best: str | None = None
    for known in PRICING:
        if model.startswith(known) and (best is None or len(known) > len(best)):
            best = known
    return PRICING[best] if best is not None else None


def estimate_tokens(text: str) -> int:
    """Heuristic token count: ~4 characters per token, minimum 1 for non-empty text."""
    if not text:
        return 0
    return max(1, round(len(text) / CHARS_PER_TOKEN))


def compute_cost(
    model: str,
    input_tokens: int | None,
    output_tokens: int | None,
    prompt: str = "",
    completion: str = "",
) -> CostBreakdown | None:
    """Compute the cost of one LLM call.

    Falls back to :func:`estimate_tokens` when token counts are missing.
    Returns ``None`` when the model has no pricing entry.
    """
    pricing = resolve_pricing(model)
    if pricing is None:
        return None
    estimated = input_tokens is None or output_tokens is None
    in_toks = input_tokens if input_tokens is not None else estimate_tokens(prompt)
    out_toks = output_tokens if output_tokens is not None else estimate_tokens(completion)
    in_rate, out_rate = pricing
    return CostBreakdown(
        model=model,
        input_tokens=in_toks,
        output_tokens=out_toks,
        input_cost_usd=in_toks * in_rate / 1_000_000,
        output_cost_usd=out_toks * out_rate / 1_000_000,
        estimated=estimated,
    )
