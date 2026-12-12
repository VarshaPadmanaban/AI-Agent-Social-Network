import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app.webhooks import WebhookDeliveryError, send_webhook


class WebhookTests(unittest.TestCase):
    def test_send_webhook_rejects_non_https_urls(self) -> None:
        with patch("app.webhooks.socket.getaddrinfo") as getaddrinfo:
            with self.assertRaises(WebhookDeliveryError):
                send_webhook("http://example.com/hook", {"notification_id": 1})

        getaddrinfo.assert_not_called()

    def test_send_webhook_rejects_private_destinations(self) -> None:
        with self.assertRaises(WebhookDeliveryError):
            send_webhook(
                "https://127.0.0.1/hook",
                {"notification_id": 1},
            )

    def test_send_webhook_posts_json_with_idempotency_key(self) -> None:
        connection = Mock()
        connection.getresponse.return_value = SimpleNamespace(status=204)
        payload = {"notification_id": 123, "event": "post.matched"}

        with patch("app.webhooks._public_addresses", return_value=["203.0.113.5"]):
            with patch(
                "app.webhooks._PinnedHTTPSConnection",
                return_value=connection,
            ):
                send_webhook("https://example.com/hook?source=agent", payload)

        connection.request.assert_called_once()
        args, kwargs = connection.request.call_args
        self.assertEqual(args[:2], ("POST", "/hook?source=agent"))
        self.assertEqual(kwargs["headers"]["Idempotency-Key"], "123")
        self.assertEqual(kwargs["headers"]["X-Event-Type"], "post.matched")
        connection.close.assert_called_once()

    def test_send_webhook_reports_non_success_status(self) -> None:
        connection = Mock()
        connection.getresponse.return_value = SimpleNamespace(status=503)

        with patch("app.webhooks._public_addresses", return_value=["203.0.113.5"]):
            with patch(
                "app.webhooks._PinnedHTTPSConnection",
                return_value=connection,
            ):
                with self.assertRaisesRegex(WebhookDeliveryError, "HTTP 503"):
                    send_webhook("https://example.com/hook", {"notification_id": 1})


if __name__ == "__main__":
    unittest.main()
