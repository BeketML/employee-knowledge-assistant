import pytest

from assistant.ingestion.chunking import Section, parse_markdown, split_text


def test_title_and_sections():
    document = parse_markdown("# Pets\n\nIntro.\n\n## Dogs\n\nOn Friday.\n\n### Size\n\nSmall.\n\n## Empty\n")

    assert document.title == "Pets"
    assert document.sections == [
        Section("Pets", "Intro."),
        Section("Dogs", "On Friday.\n\n### Size\n\nSmall."),
    ]


def test_document_without_title_is_rejected():
    with pytest.raises(ValueError, match="Title"):
        parse_markdown("## Dogs\n\nOn Friday.")


def test_short_text_is_one_chunk():
    assert split_text("One.\n\nTwo.", max_chars=100) == ["One.\n\nTwo."]


def test_chunks_end_at_paragraphs():
    assert split_text("aaaa\n\nbbbb\n\ncccc", max_chars=10) == ["aaaa\n\nbbbb", "cccc"]


def test_long_paragraph_is_cut_between_words():
    text = "word " * 50
    chunks = split_text(text, max_chars=30)

    assert all(len(chunk) <= 30 for chunk in chunks)
    assert " ".join(chunks).split() == text.split()
