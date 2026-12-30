"""Measure retrieval and refusals on questions.json: python -m evaluation.run

The script uses the provider from the settings. With Bedrock, it makes paid model calls.
"""

import json
from pathlib import Path

from assistant.core.config import Settings
from assistant.factory import build_agent

QUESTIONS = Path(__file__).parent / "questions.json"


def main() -> None:
    settings = Settings()
    agent = build_agent(settings)
    retriever = agent.retriever
    if not retriever.is_ready():
        raise SystemExit("The index is empty. Run: python -m assistant.ingestion.run")

    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    answerable = [item for item in questions if item["path"]]
    unanswerable = [item for item in questions if not item["path"]]

    print(f"Retrieval: is the correct section in the top {settings.top_k}?")
    hits = 0
    for item in answerable:
        passages = retriever.search(item["question"]).passages
        found = any((p.path, p.section) == (item["path"], item["section"]) for p in passages)
        hits += found
        best = passages[0].score if passages else 0.0
        print(f"  {'hit ' if found else 'MISS'}  best score {best:.2f}  {item['question']}")

    print("\nRefusal: does the answer to an unanswerable question cite no source? Read the answers too.")
    refusals = 0
    for item in unanswerable:
        *_, answer = agent.run(item["question"], [])
        refused = not answer.sources
        refusals += refused
        print(f"  {'refused ' if refused else 'ANSWERED'}  {item['question']}\n            {answer.text}")

    print(f"\nProvider: {settings.provider}, chat model: {agent.model.model_id}")
    print(f"Retrieval hit rate: {hits}/{len(answerable)}")
    print(f"Refusal rate: {refusals}/{len(unanswerable)}")


if __name__ == "__main__":
    main()
