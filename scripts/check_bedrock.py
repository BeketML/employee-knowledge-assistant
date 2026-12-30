"""Check the AWS access of the current settings: python -m scripts.check_bedrock

It makes a few small paid calls and writes one test turn to the history table, if there is one.
It prints error codes and hints, but no credentials.
"""

from collections.abc import Callable
from urllib.error import HTTPError
from urllib.request import urlopen
from uuid import uuid4

import boto3
from botocore.exceptions import ClientError
from pydantic import ValidationError

from assistant.agent.tools import SEARCH_TOOL
from assistant.core.config import Settings
from assistant.factory import build_providers, build_retriever, build_sessions, build_source_links
from assistant.providers.base import ChatModel, Embedder, Message, OutputLimitReached, ToolCall, Usage
from assistant.search.base import Passage
from assistant.search.filters import Filters
from assistant.search.knowledge_base import KnowledgeBaseRetriever

QUERY = "How many days of paid leave do employees get?"
HINTS = {
    "credentials": "Run `aws configure`, or set AWS_PROFILE. For Docker, write the keys to .env."
    " Temporary keys can be expired.",
    "chat model": "Check BEDROCK_CHAT_MODEL_ID, AWS_REGION, the access of your account to the model and the"
    " permission bedrock:InvokeModelWithResponseStream. Many models need an inference profile ID."
    " The model must support tools with streaming, and MAX_OUTPUT_TOKENS.",
    "embeddings": "Check BEDROCK_EMBEDDING_MODEL_ID, AWS_REGION, the access of your account to the model and"
    " the permission bedrock:InvokeModel.",
    "knowledge base": "Check KNOWLEDGE_BASE_ID, AWS_REGION and the permission bedrock:Retrieve."
    " KNOWLEDGE_BASE_DOCUMENTS_URI works only with an OpenSearch Serverless vector store.",
    "reranker": "Check RERANK_MODEL_ARN, that the model exists in AWS_REGION, and the permissions"
    " bedrock:Rerank and bedrock:InvokeModel.",
    "source links": "Check AWS_REGION and the permission s3:GetObject for the document bucket.",
    "history table": "Check HISTORY_TABLE, AWS_REGION, the keys session_id (string) and created_at (number),"
    " and the permissions dynamodb:Query and dynamodb:PutItem.",
}
CREDENTIALS_CODES = {
    "NoCredentialsError",
    "PartialCredentialsError",
    "ProfileNotFound",
    "TokenRetrievalError",
    "UnauthorizedSSOTokenError",
    "ExpiredToken",
    "ExpiredTokenException",
    "InvalidClientTokenId",
    "InvalidSignatureException",
    "SignatureDoesNotMatch",
    "UnrecognizedClientException",
}


class CheckFailed(Exception):
    """AWS answered, but the result is not usable. The text is the hint."""


def describe(error: Exception, hint: str) -> str:
    if isinstance(error, CheckFailed):
        return str(error)
    cause = error.__cause__ or error  # a ProviderError keeps the AWS error as its cause
    if isinstance(cause, ClientError):
        code = cause.response["Error"]["Code"]
        if code == "ValidationException":  # only the message says which parameter is wrong
            return f"{code}: {cause.response['Error'].get('Message', '')} {hint}"
    else:
        code = type(cause).__name__
    return f"{code}. {HINTS['credentials'] if code in CREDENTIALS_CODES else hint}"


def run_check(name: str, check: Callable[[], str]) -> bool:
    try:
        result = check()
    except Exception as error:
        print(f"FAIL  {name}: {describe(error, HINTS[name])}")
        return False
    print(f"OK    {name}: {result}")
    return True


def check_credentials(settings: Settings) -> str:
    boto3.client("sts", region_name=settings.aws_region).get_caller_identity()
    return f"accepted by AWS, region {settings.aws_region}"


def check_chat(model: ChatModel) -> str:
    """The same request as in the service: a system prompt, a tool, streaming and the output limit."""
    messages = [Message("user", "Say hello.")]
    items = list(model.stream("Answer in one short sentence.", messages, [SEARCH_TOOL]))
    if any(isinstance(item, OutputLimitReached) for item in items):
        raise CheckFailed("The answer was cut. Set a higher MAX_OUTPUT_TOKENS.")
    if not any(isinstance(item, str | ToolCall) for item in items):
        raise CheckFailed("The model returned nothing. Choose another BEDROCK_CHAT_MODEL_ID.")
    tokens = sum(item.output_tokens for item in items if isinstance(item, Usage))
    return f"the model answered with {tokens} output tokens"


def check_embeddings(embedder: Embedder) -> str:
    return f"the vector has {len(embedder.embed(QUERY).vector)} numbers"


def check_knowledge_base(retriever: KnowledgeBaseRetriever) -> str:
    managers = len(retriever.search(QUERY, Filters("manager")).passages)
    if not managers:
        raise CheckFailed("No passages. Start a sync of the data source and wait until it is complete.")
    employees = len(retriever.search(QUERY).passages)
    if not employees:
        raise CheckFailed(
            "Managers get passages, but employees do not. Give each public document a file"
            ' <name>.metadata.json with "role": "employee", then sync the data source again.'
        )
    return f"{managers} passages for managers, {employees} for employees"


def check_reranker(retriever: KnowledgeBaseRetriever) -> str:
    passages = [
        Passage(number, "", "", "", "en", text, 0.0)
        for number, text in enumerate(["The office has a garden.", "Employees get 26 days of paid leave."])
    ]
    return f"{len(retriever.rerank(QUERY, passages))} passages were ordered"


def check_history(settings: Settings) -> str:
    sessions = build_sessions(settings)
    session_id = uuid4()
    sessions.add_turn(session_id, "Access check", "Access check")
    sessions.history(session_id)
    return f"one test turn was written, it expires after {settings.history_ttl_days} day(s)"


def check_source_link(settings: Settings, retriever: KnowledgeBaseRetriever) -> str:
    links = build_source_links(settings)
    passages = retriever.search(QUERY, Filters("manager")).passages
    urls = [url for passage in passages if links and (url := links.url(passage.path))]
    if not urls:
        raise CheckFailed("No passage has an S3 file. Links work only with an S3 data source.")
    try:
        with urlopen(urls[0], timeout=30):
            return "a signed link opens"
    except HTTPError as error:  # the text of the error can contain the link, so only the status is printed
        raise CheckFailed(f"S3 returned {error.code}. Allow s3:GetObject and check AWS_REGION.") from None


def select_checks(settings: Settings) -> dict[str, Callable[[], str]]:
    """Return only the checks of the services that these settings use."""
    model, embedder = build_providers(settings)
    checks = {"chat model": lambda: check_chat(model)}
    if settings.knowledge_base_id:
        # Without the reranker, because a search hides its errors. It has its own check.
        plain = build_retriever(settings.model_copy(update={"rerank_model_arn": ""}), embedder)
        checks["knowledge base"] = lambda: check_knowledge_base(plain)
        if settings.rerank_model_arn:
            checks["reranker"] = lambda: check_reranker(build_retriever(settings, embedder))
        if settings.source_link_ttl_seconds:
            checks["source links"] = lambda: check_source_link(settings, plain)
    else:
        checks["embeddings"] = lambda: check_embeddings(embedder)
    if settings.history_table:
        checks["history table"] = lambda: check_history(settings)
    return checks


def main() -> None:
    try:
        settings = Settings()
    except ValidationError as error:  # the settings hide the values in this error
        raise SystemExit(f"FAIL  settings: {error}") from None
    if settings.provider != "bedrock":
        raise SystemExit("FAIL  settings: set PROVIDER=bedrock in .env or in the shell")
    if not run_check("credentials", lambda: check_credentials(settings)):
        raise SystemExit(1)  # every other check would fail with the same error
    results = [run_check(name, check) for name, check in select_checks(settings).items()]
    if not all(results):
        raise SystemExit(1)
    print("Everything that these settings use is available.")


if __name__ == "__main__":
    main()
