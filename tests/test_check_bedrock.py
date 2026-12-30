import pytest
from botocore.exceptions import ClientError, NoCredentialsError

from assistant.core.config import Settings
from assistant.providers.base import OutputLimitReached, ProviderError, Usage
from assistant.search.base import SearchResult
from scripts.check_bedrock import (
    HINTS,
    CheckFailed,
    check_chat,
    check_knowledge_base,
    run_check,
    select_checks,
)
from tests.conftest import ScriptedModel


def aws_error(code):
    error = ProviderError(code)
    error.__cause__ = ClientError({"Error": {"Code": code, "Message": "private text"}}, "Converse")
    return error


def failing(error):
    def check():
        raise error

    return check


@pytest.mark.parametrize(
    ("error", "code", "hint"),
    [
        (aws_error("AccessDeniedException"), "AccessDeniedException", "chat model"),
        (aws_error("ExpiredTokenException"), "ExpiredTokenException", "credentials"),
        (NoCredentialsError(), "NoCredentialsError", "credentials"),
    ],
)
def test_failure_is_one_line_with_a_hint(capsys, error, code, hint):
    assert run_check("chat model", failing(error)) is False

    assert capsys.readouterr().out == f"FAIL  chat model: {code}. {HINTS[hint]}\n"


def test_validation_error_shows_the_message(capsys):
    run_check("chat model", failing(aws_error("ValidationException")))

    assert "ValidationException: private text" in capsys.readouterr().out


def test_success_is_one_line(capsys):
    assert run_check("chat model", lambda: check_chat(ScriptedModel(["Hello.", Usage(5, 2)])))

    assert capsys.readouterr().out == "OK    chat model: the model answered with 2 output tokens\n"


def test_cut_answer_is_a_failure():
    with pytest.raises(CheckFailed, match="MAX_OUTPUT_TOKENS"):
        check_chat(ScriptedModel(["Hel", OutputLimitReached()]))


def test_documents_without_a_role_are_explained():
    class StubRetriever:
        def search(self, query, filters=None):
            return SearchResult(["passage"] if filters else [], 0)

    with pytest.raises(CheckFailed, match="metadata.json"):
        check_knowledge_base(StubRetriever())


@pytest.mark.parametrize(
    ("options", "names"),
    [
        ({}, ["chat model", "embeddings"]),
        (
            {
                "knowledge_base_id": "kb",
                "rerank_model_arn": "arn",
                "source_link_ttl_seconds": 300,
                "history_table": "table",
            },
            ["chat model", "knowledge base", "reranker", "source links", "history table"],
        ),
    ],
)
def test_only_used_services_are_checked(options, names, monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    settings = Settings(_env_file=None, provider="bedrock", bedrock_chat_model_id="chat", **options)

    assert list(select_checks(settings)) == names
