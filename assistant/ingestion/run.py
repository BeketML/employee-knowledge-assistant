"""Read the handbook into the vector store: python -m assistant.ingestion.run"""

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

from assistant.core.config import Settings
from assistant.core.logs import configure_logging
from assistant.factory import build_providers
from assistant.ingestion.chunking import Document, parse_markdown, split_text
from assistant.providers.base import Embedder
from assistant.search.filters import PUBLIC, DocumentMetadata
from assistant.search.vector_store import IndexedDocument, NewChunk, VectorStore

logger = logging.getLogger("assistant.ingestion.run")  # __name__ is "__main__" with python -m


@dataclass
class IngestReport:
    updated: int = 0
    unchanged: int = 0
    deleted: int = 0


def read_metadata(file: Path) -> DocumentMetadata:
    """Read `<name>.md.metadata.json`. Amazon Bedrock Knowledge Bases use the same file format."""
    sidecar = file.with_name(f"{file.name}.metadata.json")
    if not sidecar.exists():
        return PUBLIC
    metadata = DocumentMetadata(**json.loads(sidecar.read_text(encoding="utf-8"))["metadataAttributes"])
    if metadata.role not in ("employee", "manager"):  # a typing error must not open a document
        raise ValueError(f"Unknown role in {sidecar.name}")
    return metadata


def embed_document(document: Document, embedder: Embedder, max_chars: int) -> list[NewChunk]:
    return [
        # The title and the heading are part of the vector, because the text often does not repeat them.
        NewChunk(section.heading, text, embedder.embed(f"{document.title}\n{section.heading}\n{text}").vector)
        for section in document.sections
        for text in split_text(section.text, max_chars)
    ]


def ingest(handbook: Path, store: VectorStore, embedder: Embedder, max_chars: int) -> IngestReport:
    """Bring the store to the state of the folder. A second run changes nothing."""
    files = {file.relative_to(handbook).as_posix(): file for file in sorted(handbook.glob("*/*.md"))}
    if not files:  # a wrong path must not delete the whole index
        raise SystemExit(f"No documents found: {handbook}/<language>/<name>.md")

    report = IngestReport()
    known = store.fingerprints()
    for path, file in files.items():
        markdown = file.read_text(encoding="utf-8")
        metadata = read_metadata(file)
        content = f"{embedder.model_id}\n{max_chars}\n{metadata}\n{markdown}"
        fingerprint = hashlib.sha256(content.encode()).hexdigest()
        if known.get(path) == fingerprint:
            report.unchanged += 1
            continue
        document = parse_markdown(markdown)
        store.replace_document(
            IndexedDocument(
                path=path,
                title=document.title,
                language=path.split("/")[0],
                embedding_model=embedder.model_id,
                fingerprint=fingerprint,
                chunks=embed_document(document, embedder, max_chars),
                metadata=metadata,
            )
        )
        report.updated += 1

    for path in known.keys() - files.keys():
        store.delete_document(path)
        report.deleted += 1
    return report


def main() -> None:
    configure_logging()
    settings = Settings()
    if settings.knowledge_base_id:  # the local index is not used
        logger.info("ingest_skipped")
        return
    _, embedder = build_providers(settings)
    store = VectorStore(settings.index_path)
    report = ingest(settings.handbook_dir, store, embedder, settings.max_chunk_chars)
    logger.info("ingest_finished", extra={"fields": vars(report)})


if __name__ == "__main__":
    main()
