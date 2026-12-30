from urllib.parse import parse_qs, urlsplit

import pytest
from botocore.exceptions import NoCredentialsError

from assistant.providers.bedrock import create_client
from assistant.search.source_links import SourceLinks


@pytest.fixture
def links(monkeypatch):
    """Signing needs no network, so the test uses the real client with invented credentials."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    return SourceLinks(create_client("s3", "eu-central-1"), ttl_seconds=300)


def test_link_is_regional_and_short_lived(links):
    url = urlsplit(links.url("s3://docs/en/leave policy.md"))
    query = parse_qs(url.query)

    assert (url.scheme, url.netloc) == ("https", "docs.s3.eu-central-1.amazonaws.com")
    assert url.path == "/en/leave%20policy.md"
    assert query["X-Amz-Expires"] == ["300"]
    assert query["response-content-type"] == ["text/plain; charset=utf-8"]


@pytest.mark.parametrize("path", ["", "en/leave.md", "https://example.com/a.md", "s3://docs", "s3://docs/"])
def test_other_paths_have_no_link(links, path):
    assert links.url(path) is None


def test_failed_signing_gives_no_link():
    class NoCredentialsClient:
        def generate_presigned_url(self, *args, **kwargs):
            raise NoCredentialsError()

    assert SourceLinks(NoCredentialsClient(), 300).url("s3://docs/a.md") is None
