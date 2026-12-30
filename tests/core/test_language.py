import pytest

from assistant.core.language import detect_language


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("How do I get a badge?", "en"),
        ("Как подключить VPN?", "ru"),
        ("Демалыс неше күн?", "kk"),
        ("12345", "en"),
    ],
)
def test_detect_language(text, language):
    assert detect_language(text) == language
