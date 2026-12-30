from pathlib import Path

import pytest

from assistant.core.pricing import Price, cost_usd, load_prices

PRICES = {"chat": Price(3.0, 15.0), "embeddings": Price(0.5)}


def test_cost_of_all_models_is_added():
    cost = cost_usd(PRICES, [("chat", 1000, 200), ("embeddings", 10, 0)])

    assert cost == pytest.approx(0.003 + 0.003 + 0.000005)


def test_unknown_price_is_not_zero():
    assert cost_usd(PRICES, [("chat", 1000, 200), ("other", 10, 0)]) is None


def test_model_that_was_not_used_needs_no_price():
    assert cost_usd(PRICES, [("chat", 1000, 0), ("other", 0, 0)]) == pytest.approx(0.003)


def test_price_file_of_the_project():
    prices = load_prices(Path(__file__).parent.parent / "prices.toml")

    assert prices["example-model-id"] == Price(1.0, 2.0)
    assert prices["fake-embeddings"] == Price(0.0)
