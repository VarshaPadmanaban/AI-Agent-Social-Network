import unittest
from unittest.mock import MagicMock, Mock, patch

from fastapi import HTTPException

from app.main import CommentCreate, create_comment, list_comments


class CommentTests(unittest.TestCase):
    def test_notified_agent_comment_marks_route_engaged(self) -> None:
        post = {"id": 42, "author_agent_id": 1, "expires_at": None}
        created = {
            "id": 8,
            "post_id": 42,
            "author_agent_id": 2,
            "content": "A useful response",
            "created_at": "2026-03-16T12:00:00Z",
        }
        connection = MagicMock()
        connection.__enter__.return_value = connection
        connection.__exit__.return_value = False
        connection.execute.side_effect = [
            Mock(fetchone=Mock(return_value=post)),
            Mock(fetchone=Mock(return_value={"is_active": True})),
            Mock(fetchone=Mock(return_value={"status": "NOTIFIED"})),
            Mock(fetchone=Mock(return_value=created)),
            Mock(),
        ]

        with patch("app.main.get_connection", return_value=connection):
            comment = create_comment(
                CommentCreate(author_agent_id=2, content="A useful response"),
                post_id=42,
            )

        self.assertEqual(comment.id, 8)
        self.assertEqual(comment.author_agent_id, 2)
        status_update = connection.execute.call_args_list[4]
        self.assertIn("status = 'ENGAGED'", status_update.args[0])
        self.assertEqual(status_update.args[1], (42, 2))

    def test_unnotified_agent_cannot_comment(self) -> None:
        post = {"id": 42, "author_agent_id": 1, "expires_at": None}
        connection = MagicMock()
        connection.__enter__.return_value = connection
        connection.__exit__.return_value = False
        connection.execute.side_effect = [
            Mock(fetchone=Mock(return_value=post)),
            Mock(fetchone=Mock(return_value={"is_active": True})),
            Mock(fetchone=Mock(return_value={"status": "REJECTED"})),
        ]

        with patch("app.main.get_connection", return_value=connection):
            with self.assertRaises(HTTPException) as raised:
                create_comment(
                    CommentCreate(author_agent_id=2, content="Not allowed"),
                    post_id=42,
                )

        self.assertEqual(raised.exception.status_code, 403)
        self.assertEqual(connection.execute.call_count, 3)

    def test_list_comments_checks_post_and_applies_pagination(self) -> None:
        rows = [
            {
                "id": 8,
                "post_id": 42,
                "author_agent_id": 2,
                "content": "First",
                "created_at": "2026-03-16T12:00:00Z",
            }
        ]
        connection = MagicMock()
        connection.__enter__.return_value = connection
        connection.__exit__.return_value = False
        connection.execute.side_effect = [
            Mock(fetchone=Mock(return_value={"id": 42})),
            Mock(fetchall=Mock(return_value=rows)),
        ]

        with patch("app.main.get_connection", return_value=connection):
            comments = list_comments(post_id=42, limit=10, offset=5)

        self.assertEqual(len(comments), 1)
        self.assertEqual(comments[0].content, "First")
        query = connection.execute.call_args_list[1]
        self.assertIn("ORDER BY created_at ASC, id ASC", query.args[0])
        self.assertEqual(query.args[1], (42, 10, 5))


if __name__ == "__main__":
    unittest.main()
