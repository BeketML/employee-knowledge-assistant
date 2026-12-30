import json
from pathlib import Path

from assistant.ingestion.chunking import parse_markdown

ROOT = Path(__file__).parents[1]


def test_evaluation_questions_point_to_real_sections():
    for item in json.loads((ROOT / "evaluation" / "questions.json").read_text(encoding="utf-8")):
        if item["path"]:
            document = parse_markdown((ROOT / "handbook" / item["path"]).read_text(encoding="utf-8"))
            assert item["section"] in [section.heading for section in document.sections]
