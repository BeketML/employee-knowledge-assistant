"""Split a markdown document into sections, and long sections into chunks."""

import textwrap
from dataclasses import dataclass


@dataclass(frozen=True)
class Section:
    heading: str
    text: str


@dataclass(frozen=True)
class Document:
    title: str
    sections: list[Section]


def parse_markdown(markdown: str) -> Document:
    """Read the title from the `# ` line and one section from each `## ` heading."""
    # shortcut: a "## " line inside a code block starts a section, use a markdown parser if you need code
    title = ""
    heading = ""
    lines: list[str] = []
    sections: list[Section] = []

    def close_section() -> None:
        text = "\n".join(lines).strip()
        if text:
            sections.append(Section(heading or title, text))
        lines.clear()

    for line in markdown.splitlines():
        if line.startswith("# ") and not title:
            title = line.removeprefix("# ").strip()
        elif line.startswith("## "):
            close_section()
            heading = line.removeprefix("## ").strip()
        else:
            lines.append(line)
    close_section()

    if not title:
        raise ValueError("The document has no '# Title' line")
    return Document(title, sections)


def split_text(text: str, max_chars: int) -> list[str]:
    """Join paragraphs into chunks of at most max_chars. Only a longer paragraph is cut."""
    chunks: list[str] = []
    current = ""
    for paragraph in text.split("\n\n"):
        paragraph = paragraph.strip()
        pieces = [paragraph] if len(paragraph) <= max_chars else textwrap.wrap(paragraph, max_chars)
        for piece in pieces:
            if current and len(current) + 2 + len(piece) > max_chars:
                chunks.append(current)
                current = piece
            else:
                current = f"{current}\n\n{piece}".strip()
    if current:
        chunks.append(current)
    return chunks
