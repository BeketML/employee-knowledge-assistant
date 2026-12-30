import pytest

from assistant.agent.tools import build_filters


@pytest.mark.parametrize(
    ("arguments", "years"),
    [
        ({}, (None, None)),
        ({"year_start": 2026, "year_end": 2024}, (2024, 2026)),
        ({"year_start": 2025}, (2025, 2025)),
        ({"year_start": "2025", "year_end": 99999}, (None, None)),
    ],
)
def test_years_from_the_model_are_checked(arguments, years):
    filters = build_filters(arguments, "employee")

    assert (filters.year_start, filters.year_end) == years
