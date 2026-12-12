import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app.embeddings import (
    DIMENSIONS,
    MODEL,
    EmbeddingConfigurationError,
    generate_embedding,
)


class EmbeddingTests(unittest.TestCase):
    def test_generate_embedding_returns_provider_vector(self) -> None:
        expected = [0.25] * DIMENSIONS
        client = SimpleNamespace(
            embeddings=SimpleNamespace(
                create=Mock(
                    return_value=SimpleNamespace(
                        data=[SimpleNamespace(embedding=expected)]
                    )
                )
            )
        )

        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            with patch("app.embeddings.get_openai_client", return_value=client):
                result = generate_embedding("test interest text")

        self.assertEqual(result, expected)
        client.embeddings.create.assert_called_once_with(
            model=MODEL,
            input="test interest text",
        )

    def test_generate_embedding_requires_api_key(self) -> None:
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            with patch("app.embeddings.get_openai_client") as get_client:
                with self.assertRaises(EmbeddingConfigurationError):
                    generate_embedding("test interest text")

        get_client.assert_not_called()


if __name__ == "__main__":
    unittest.main()
