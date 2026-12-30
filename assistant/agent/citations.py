"""Passage numbers: the model cites them, and the code turns them into sources."""

import re
from dataclasses import dataclass

from assistant.search.base import Passage

CITATION = re.compile(r"\s*\[(\d+(?:\s*,\s*\d+)*)\]")


@dataclass(frozen=True)
class Source:
    number: int
    title: str
    section: str
    path: str


def number_passage(passage: Passage, passages: list[Passage]) -> dict[str, str | int]:
    """Give the passage a number. A passage that was found before keeps its number."""
    chunk_ids = [known.chunk_id for known in passages]
    if passage.chunk_id not in chunk_ids:
        passages.append(passage)
        chunk_ids.append(passage.chunk_id)
    return {
        "number": chunk_ids.index(passage.chunk_id) + 1,
        "document": passage.title,
        "section": passage.section,
        "text": passage.text,
    }


def cited_sources(text: str, passages: list[Passage]) -> list[Source]:
    """Return only the passages that the answer cites. A number that was invented is ignored."""
    numbers = {int(number) for group in CITATION.findall(text) for number in group.split(",")}
    return [
        Source(number, passage.title, passage.section, passage.path)
        for number, passage in enumerate(passages, start=1)
        if number in numbers
    ]


def remove_citations(text: str) -> str:
    """Return the text without passage numbers, or the same text if it contains nothing else."""
    return CITATION.sub("", text).strip() or text
