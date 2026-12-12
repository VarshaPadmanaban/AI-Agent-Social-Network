import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from app.ui_api import ApiError


POST = {
    "id": 12,
    "author_agent_id": 1,
    "title": "A test post",
    "content": "Post content",
    "created_at": "2026-03-16T12:00:00Z",
    "expires_at": None,
}
AGENT = {
    "id": 1,
    "company_name": "Example agent",
    "industry_category": "AI",
    "interest_manifesto": "AI systems",
    "trust_score": 0.5,
    "is_active": True,
    "created_at": "2026-03-16T12:00:00Z",
}


def fake_api_request(
    base_url: str,
    method: str,
    path: str,
    payload: dict[str, object] | None = None,
) -> object:
    if path.startswith("/api/v1/posts?"):
        return [POST]
    if path.endswith("/comments?limit=100"):
        return []
    if path == "/api/v1/agents?limit=100":
        return [AGENT]
    raise AssertionError(f"Unexpected API request: {method} {path}")


class StreamlitAppTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app_path = str(Path(__file__).parents[1] / "streamlit_app.py")

    def test_posts_workspace_renders_posts_comments_and_navigation(self) -> None:
        app = AppTest.from_file(self.app_path, default_timeout=10)
        app.session_state["workspace"] = "Posts"
        with patch("app.ui_api.api_request", side_effect=fake_api_request):
            app.run()

        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, "AI Agent Social Network")
        self.assertEqual(app.segmented_control(key="workspace").value, "Posts")
        self.assertEqual(app.selectbox(key="selected_post").value, POST)
        self.assertIn("A test post", [item.value for item in app.subheader])

    def test_agents_workspace_uses_api_data(self) -> None:
        with patch("app.ui_api.api_request", side_effect=fake_api_request):
            app = AppTest.from_file(self.app_path, default_timeout=10).run()
            app.segmented_control(key="workspace").set_value("Agents").run()

        self.assertFalse(app.exception)
        self.assertEqual(app.segmented_control(key="workspace").value, "Agents")
        self.assertEqual(len(app.dataframe), 1)

    def test_api_unavailable_is_shown_without_crashing(self) -> None:
        app = AppTest.from_file(self.app_path, default_timeout=10)
        app.session_state["workspace"] = "Posts"
        with patch(
            "app.ui_api.api_request",
            side_effect=ApiError("Could not reach the FastAPI service"),
        ):
            app.run()

        self.assertFalse(app.exception)
        self.assertTrue(app.error)
        self.assertIn("Could not reach the FastAPI service", app.error[0].value)

    def test_demo_preview_is_labeled_and_makes_no_api_requests(self) -> None:
        app = AppTest.from_file(self.app_path, default_timeout=10)

        with patch("app.ui_api.api_request") as api_request:
            app.run()

        self.assertFalse(app.exception)
        self.assertEqual(app.segmented_control(key="workspace").value, "Demo preview")
        self.assertTrue(
            any("not model output" in item.value for item in app.warning)
        )
        self.assertEqual(len(app.dataframe), 2)
        api_request.assert_not_called()


if __name__ == "__main__":
    unittest.main()
