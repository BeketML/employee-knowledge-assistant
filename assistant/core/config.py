"""Settings from environment variables and the .env file."""

from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_ignore_empty=True, extra="ignore", hide_input_in_errors=True
    )

    provider: Literal["fake", "bedrock"] = "fake"
    aws_region: str = "us-east-1"
    bedrock_chat_model_id: str = ""
    bedrock_embedding_model_id: str = "amazon.titan-embed-text-v2:0"
    max_output_tokens: int = Field(4096, ge=1)

    # If set, the search uses this knowledge base and not the local index.
    knowledge_base_id: str = ""
    knowledge_base_documents_uri: str = ""  # s3://bucket/handbook, with one folder for each language
    rerank_model_arn: str = ""
    source_link_ttl_seconds: int = Field(0, ge=0, le=3600)  # 0 = the sources have no links

    handbook_dir: Path = Path("handbook")
    index_path: Path = Path("data/index.db")
    prices_path: Path = Path("prices.toml")
    max_chunk_chars: int = Field(1200, ge=100)

    top_k: int = Field(6, ge=1, le=20)
    min_score: float = Field(0.1, ge=0, le=1)
    max_searches: int = Field(8, ge=1, le=20)  # a question about several things needs one for each
    max_history_turns: int = Field(6, ge=0)
    max_sessions: int = Field(1000, ge=1)
    history_table: str = ""  # DynamoDB table. Without it, the history is in memory
    history_ttl_days: int = Field(1, ge=1)

    api_token: SecretStr | None = None
    trust_caller_role: bool = False

    @model_validator(mode="after")
    def require_chat_model(self) -> Self:
        if self.provider == "bedrock" and not self.bedrock_chat_model_id:
            raise ValueError("Set BEDROCK_CHAT_MODEL_ID when PROVIDER=bedrock")
        if self.knowledge_base_id and self.provider != "bedrock":
            raise ValueError("KNOWLEDGE_BASE_ID needs PROVIDER=bedrock")
        return self
