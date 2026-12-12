import unittest
from unittest.mock import MagicMock, Mock, patch

from app.main import ROUTING_MATCH_THRESHOLD, notify_post, route_post
from app.webhooks import WebhookDeliveryError


class RoutingTests(unittest.TestCase):
    def test_route_post_filters_candidates_and_persists_decisions(self) -> None:
        post = {
            "id": 42,
            "author_agent_id": 1,
            "title": "Post title",
            "content": "Post content",
            "embedding": [0.1, 0.2],
            "expires_at": None,
        }
        candidates = [
            {
                "id": 2,
                "company_name": "Relevant",
                "industry_category": "AI",
                "interest_manifesto": "Relevant interest",
                "vector_score": 0.91,
            },
            {
                "id": 3,
                "company_name": "Unrelated",
                "industry_category": "Retail",
                "interest_manifesto": "Unrelated interest",
                "vector_score": 0.42,
            },
        ]
        connection = MagicMock()
        connection.__enter__.return_value = connection
        connection.__exit__.return_value = False
        connection.execute.side_effect = [
            Mock(fetchone=Mock(return_value=post)),
            Mock(fetchone=Mock(return_value={"routed": False})),
            Mock(fetchall=Mock(return_value=candidates)),
        ]

        with patch("app.main.get_connection", return_value=connection):
            with patch(
                "app.main.rerank_candidates",
                return_value={2: 0.92, 3: 0.2},
            ) as rerank:
                result = route_post(42)

        self.assertEqual(result.match_threshold, ROUTING_MATCH_THRESHOLD)
        self.assertEqual([agent.agent_id for agent in result.candidates], [2, 3])
        self.assertTrue(result.candidates[0].is_match)
        self.assertFalse(result.candidates[1].is_match)

        candidate_query = connection.execute.call_args_list[2]
        self.assertIn("is_active = TRUE", candidate_query.args[0])
        self.assertIn("id <> %s", candidate_query.args[0])
        self.assertEqual(candidate_query.args[1][1], post["author_agent_id"])
        rerank.assert_called_once()

        inserted = connection.executemany.call_args.args[1]
        self.assertEqual([row[-1] for row in inserted], ["MATCHED", "REJECTED"])
        self.assertEqual([row[0] for row in inserted], [42, 42])

    def test_notify_post_updates_success_and_failure_statuses(self) -> None:
        claimed = [
            {
                "id": 101,
                "agent_id": 9,
                "webhook_url": "https://example.com/failing",
                "post_id": 42,
                "title": "Post title",
                "content": "Post content",
                "vector_score": 0.9,
                "rerank_score": 0.95,
            },
            {
                "id": 102,
                "agent_id": 2,
                "webhook_url": "https://example.com/success",
                "post_id": 42,
                "title": "Post title",
                "content": "Post content",
                "vector_score": 0.7,
                "rerank_score": 0.8,
            },
        ]
        connection = MagicMock()
        connection.__enter__.return_value = connection
        connection.__exit__.return_value = False
        connection.execute.side_effect = [
            Mock(fetchone=Mock(return_value={"id": 42})),
            Mock(fetchall=Mock(return_value=claimed)),
        ]

        def deliver(url: str, payload: dict[str, object]) -> None:
            if payload["notification_id"] == 101 and url.endswith("/failing"):
                raise WebhookDeliveryError("Webhook request failed or timed out")

        with patch("app.main.get_connection", return_value=connection):
            with patch("app.main.send_webhook", side_effect=deliver):
                result = notify_post(42)

        self.assertEqual(
            [(item.agent_id, item.status) for item in result.notifications],
            [(2, "NOTIFIED"), (9, "FAILED")],
        )
        self.assertEqual(
            connection.executemany.call_args.args[1],
            [
                ("NOTIFIED", 42, 2),
                ("FAILED", 42, 9),
            ],
        )


if __name__ == "__main__":
    unittest.main()
