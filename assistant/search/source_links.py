"""Short-lived links to the documents of a Knowledge Base, which are files in Amazon S3."""

import logging
from typing import Any

from botocore.exceptions import BotoCoreError, ClientError

logger = logging.getLogger(__name__)
TEXT_SUFFIXES = (".md", ".txt")


class SourceLinks:
    def __init__(self, client: Any, ttl_seconds: int) -> None:  # noqa: ANN401 (boto3 clients have no static type)
        self._client = client
        self._ttl_seconds = ttl_seconds

    def url(self, uri: str) -> str | None:
        """Sign a link to `s3://bucket/key`. Return None for another path, or if the signing fails."""
        bucket, _, key = uri.removeprefix("s3://").partition("/")
        if not uri.startswith("s3://") or not key:
            return None
        params = {"Bucket": bucket, "Key": key}
        if key.lower().endswith(TEXT_SUFFIXES):  # the browser shows the text and does not download the file
            params["ResponseContentType"] = "text/plain; charset=utf-8"
        try:
            return self._client.generate_presigned_url(
                "get_object", Params=params, ExpiresIn=self._ttl_seconds
            )
        except (BotoCoreError, ClientError):  # the answer is useful without a link too
            logger.warning("source_link_failed", exc_info=True)
            return None
