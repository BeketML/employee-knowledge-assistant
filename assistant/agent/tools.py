"""The search tool: its description for the model and the check of its arguments."""

from typing import Any

from assistant.providers.base import Tool
from assistant.search.filters import Filters, Role

SEARCH_TOOL = Tool(
    name="search_documents",
    description=(
        "Search the company documents. Returns numbered passages with the document title and section, "
        "or an empty list when nothing is relevant."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "A complete search query that is clear without the conversation.",
            },
            "year_start": {
                "type": "integer",
                "description": "First year of the period. Leave it out if the question has no year.",
            },
            "year_end": {
                "type": "integer",
                "description": "Last year of the period. The same as year_start for a single year.",
            },
        },
        "required": ["query"],
    },
)


def build_filters(arguments: dict[str, Any], role: Role) -> Filters:
    """Take the years from the model, but never the role: the model must not choose the access."""
    years = [
        year
        for year in (arguments.get("year_start"), arguments.get("year_end"))
        if isinstance(year, int) and 1900 <= year <= 2100
    ]
    return Filters(role, min(years), max(years)) if years else Filters(role)
