import os

from dotenv import load_dotenv
from openai import APIError

from app.openai_client import get_openai_client
load_dotenv()

MODEL = "text-embedding-3-small"
DIMENSIONS = 1536


class EmbeddingConfigurationError(RuntimeError):
    pass


class EmbeddingProviderError(RuntimeError):
    pass


def generate_embedding(text: str) -> list[float]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EmbeddingConfigurationError(
            "OPENAI_API_KEY must be configured to generate embeddings"
        )

    try:
        response = get_openai_client(api_key).embeddings.create(
            model=MODEL,
            input=text,
        )
    except APIError as exc:
        raise EmbeddingProviderError("OpenAI embedding request failed") from exc

    if len(response.data) != 1 or len(response.data[0].embedding) != DIMENSIONS:
        raise EmbeddingProviderError(
            f"Expected one embedding with {DIMENSIONS} dimensions"
        )

    return response.data[0].embedding
