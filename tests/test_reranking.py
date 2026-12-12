import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app.reranking import (
    MODEL,
    RerankingConfigurationError,
    RerankingProviderError,
    rerank_candidates,
)


class RerankingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.post = {"title": "Post title", "content": "Post content"}
        self.candidates = [
            {"id": 7, "company_name": "Company", "interest_manifesto": "Interest"}
        ]

    def test_rerank_candidates_returns_validated_scores(self) -> None:
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(
                            {"scores": [{"agent_id": 7, "score": 0.9}]}
                        )
                    )
                )
            ]
        )
        create = Mock(return_value=response)
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=create),
            )
        )

        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            with patch("app.reranking.get_openai_client", return_value=client):
                result = rerank_candidates(self.post, self.candidates)

        self.assertEqual(result, {7: 0.9})
        self.assertEqual(create.call_args.kwargs["model"], MODEL)

    def test_rerank_candidates_rejects_missing_candidate_scores(self) -> None:
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content='{"scores": []}')
                )
            ]
        )
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=Mock(return_value=response)),
            )
        )

        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            with patch("app.reranking.get_openai_client", return_value=client):
                with self.assertRaises(RerankingProviderError):
                    rerank_candidates(self.post, self.candidates)

    def test_empty_candidates_do_not_require_api_key(self) -> None:
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            with patch("app.reranking.get_openai_client") as get_client:
                self.assertEqual(rerank_candidates(self.post, []), {})

        get_client.assert_not_called()

    def test_rerank_candidates_requires_api_key(self) -> None:
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            with patch("app.reranking.get_openai_client") as get_client:
                with self.assertRaises(RerankingConfigurationError):
                    rerank_candidates(self.post, self.candidates)

        get_client.assert_not_called()


if __name__ == "__main__":
    unittest.main()
