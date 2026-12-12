import unittest
from unittest.mock import MagicMock, patch

from app.ui_api import ApiError, api_request


class UiApiTests(unittest.TestCase):
    def test_api_request_posts_json_and_parses_response(self) -> None:
        response = MagicMock()
        response.__enter__.return_value = response
        response.__exit__.return_value = False
        response.read.return_value = b'{"id": 14}'

        with patch("app.ui_api.urlopen", return_value=response) as urlopen:
            result = api_request(
                "http://127.0.0.1:8000/",
                "POST",
                "/api/v1/posts",
                {"title": "A test"},
            )

        self.assertEqual(result, {"id": 14})
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:8000/api/v1/posts")
        self.assertEqual(request.data, b'{"title": "A test"}')
        self.assertEqual(request.get_method(), "POST")

    def test_api_request_rejects_malformed_base_url(self) -> None:
        with patch("app.ui_api.urlopen") as urlopen:
            with self.assertRaises(ApiError):
                api_request("http://[invalid", "GET", "/api/v1/posts")

        urlopen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
