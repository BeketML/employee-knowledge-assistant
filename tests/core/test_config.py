import pytest

from assistant.core.config import Settings


def test_bedrock_needs_a_chat_model():
    with pytest.raises(ValueError, match="BEDROCK_CHAT_MODEL_ID"):
        Settings(_env_file=None, provider="bedrock", bedrock_chat_model_id="")
