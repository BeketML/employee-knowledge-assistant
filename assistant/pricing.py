"""Cost of an answer. The prices are in a TOML file, because they change without a code change."""

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Price:
    """US dollars for one million tokens."""

    input_per_million: float
    output_per_million: float = 0.0


def load_prices(path: Path) -> dict[str, Price]:
    with path.open("rb") as file:
        return {model_id: Price(**values) for model_id, values in tomllib.load(file).items()}


def cost_usd(prices: dict[str, Price], usage: list[tuple[str, int, int]]) -> float | None:
    """Add up (model ID, input tokens, output tokens). Return None if a price is not known."""
    total = 0.0
    for model_id, input_tokens, output_tokens in usage:
        if not input_tokens and not output_tokens:
            continue
        price = prices.get(model_id)
        if price is None:
            return None
        total += input_tokens * price.input_per_million + output_tokens * price.output_per_million
    return round(total / 1_000_000, 8)
