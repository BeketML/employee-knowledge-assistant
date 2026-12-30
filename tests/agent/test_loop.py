import json

from assistant.agent.loop import Agent, Answer
from assistant.core.language import INCOMPLETE_ANSWER, NO_ANSWER
from assistant.providers.base import Message, OutputLimitReached, ToolCall, Usage
from assistant.search.local import Retriever
from tests.conftest import MapEmbedder, ScriptedModel

VECTORS = {"dogs": [1, 0, 0], "обед": [0, 1, 0], "salary": [0, 0, 1]}


def search_call(query, call_id="c1"):
    return ToolCall(call_id, "search_documents", {"query": query})


def run(store, model, question="Can I bring a dog?", max_searches=2, history=()):
    retriever = Retriever(store, MapEmbedder(VECTORS), top_k=3, min_score=0.5)
    *pieces, answer = Agent(model, retriever, max_searches).run(question, list(history))
    assert isinstance(answer, Answer)
    assert "".join(pieces) == answer.text
    return answer


def tool_result(model, request, index=0):
    """The result that the model received at the end of the given request."""
    return json.loads(model.requests[request][-1].tool_results[index].text)


def test_small_talk_needs_no_search(store):
    history = [Message("user", "Hi"), Message("assistant", "Hello!")]
    model = ScriptedModel(["You are ", "welcome!", Usage(10, 3)])

    answer = run(store, model, "Thanks", history=history)

    assert (answer.text, answer.searches, answer.sources) == ("You are welcome!", 0, [])
    assert model.requests[0] == [*history, Message("user", "Thanks")]


def test_search_then_answer_with_source(store):
    model = ScriptedModel(
        [search_call("dogs"), Usage(10, 2)],
        ["Yes, on Friday [1].", Usage(20, 5)],
    )

    answer = run(store, model)

    assert answer.text == "Yes, on Friday [1]."
    assert [(s.number, s.title, s.section, s.path) for s in answer.sources] == [
        (1, "Pets", "Dogs", "en/pets.md")
    ]
    assert (answer.input_tokens, answer.output_tokens, answer.embedding_tokens) == (30, 7, 5)
    assert tool_result(model, 1)["passages"][0] == {
        "number": 1,
        "document": "Pets",
        "section": "Dogs",
        "text": "Dogs are welcome on Friday.",
    }


def test_repeated_search_continues_the_numbering(store):
    model = ScriptedModel(
        [search_call("dogs")],
        [search_call("обед"), search_call("dogs", "c2")],
        ["Lunch is at 13:00 [2]. This number is invented [7]."],
    )

    answer = run(store, model, max_searches=3)

    assert answer.searches == 3
    assert tool_result(model, 2, 0)["passages"][0]["number"] == 2
    assert tool_result(model, 2, 1)["passages"][0]["number"] == 1  # found again, the same number
    assert [source.path for source in answer.sources] == ["ru/food.md"]


def test_no_result_is_an_empty_list_for_the_model(store):
    model = ScriptedModel([search_call("salary")], ["The documents have no answer."])

    answer = run(store, model, "What is the salary?")

    assert tool_result(model, 1) == {"passages": []}
    assert answer.sources == []


def test_search_limit_is_reported_to_the_model(store):
    model = ScriptedModel([search_call("dogs")], [search_call("обед")], ["Yes [1]."])

    answer = run(store, model, max_searches=1)

    assert "limit" in tool_result(model, 2)["error"]
    assert (answer.searches, answer.text) == (1, "Yes [1].")


def test_model_that_never_answers_is_stopped(store):
    model = ScriptedModel(*[[search_call("dogs")] for _ in range(10)])

    answer = run(store, model, max_searches=1)

    assert len(model.requests) == 3
    assert answer.text == NO_ANSWER["en"]


def test_call_without_query_and_unknown_tool(store):
    model = ScriptedModel(
        [ToolCall("c1", "search_documents", {}), ToolCall("c2", "delete_files", {"query": "dogs"})],
        ["Please ask again."],
    )

    answer = run(store, model)

    assert "error" in tool_result(model, 1, 0)
    assert "error" in tool_result(model, 1, 1)
    assert answer.searches == 0


def test_empty_answer_is_replaced_in_the_language_of_the_question(store):
    assert run(store, ScriptedModel([Usage(1, 0)]), "Когда обед?").text == NO_ANSWER["ru"]


def test_cut_answer_is_marked_and_keeps_its_sources(store):
    model = ScriptedModel([search_call("dogs")], ["On Friday [1], but", OutputLimitReached()])

    answer = run(store, model)

    assert answer.text == f"On Friday [1], but\n\n{INCOMPLETE_ANSWER['en']}"
    assert [source.path for source in answer.sources] == ["en/pets.md"]


def test_cut_before_a_search_does_not_mark_the_final_answer(store):
    model = ScriptedModel([search_call("dogs"), OutputLimitReached()], ["Yes [1]."])

    assert run(store, model).text == "Yes [1]."


def test_the_model_cannot_choose_the_role(restricted_store):
    call = ToolCall("c1", "search_documents", {"query": "dogs", "role": "manager"})
    retriever = Retriever(restricted_store, MapEmbedder({"dogs": [1, 0, 0]}), top_k=10, min_score=0)

    def found(role):
        model = ScriptedModel([call], ["Done."])
        list(Agent(model, retriever, max_searches=1).run("dogs", [], role))
        return model.requests[1][-1].tool_results[0].text

    assert "secret" not in found("employee")
    assert "secret" in found("manager")
