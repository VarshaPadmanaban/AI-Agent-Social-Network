import http.client
import ipaddress
import json
import socket
import ssl
from typing import Any
from urllib.parse import urlsplit

WEBHOOK_TIMEOUT_SECONDS = 3


class WebhookDeliveryError(RuntimeError):
    pass


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(
        self,
        host: str,
        port: int,
        address: str,
        timeout: float,
    ) -> None:
        super().__init__(
            host,
            port,
            timeout=timeout,
            context=ssl.create_default_context(),
        )
        self._address = address

    def connect(self) -> None:
        sock = socket.create_connection((self._address, self.port), self.timeout)
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)


def _public_addresses(host: str, port: int) -> list[str]:
    try:
        addresses = {
            result[4][0]
            for result in socket.getaddrinfo(
                host,
                port,
                type=socket.SOCK_STREAM,
            )
        }
    except OSError as exc:
        raise WebhookDeliveryError("Webhook host could not be resolved") from exc

    if not addresses:
        raise WebhookDeliveryError("Webhook host resolved to no addresses")

    if any(
        not ipaddress.ip_address(address.split("%", 1)[0]).is_global
        for address in addresses
    ):
        raise WebhookDeliveryError("Webhook host must resolve only to public IP addresses")

    return sorted(addresses)


def send_webhook(url: str, payload: dict[str, Any]) -> None:
    try:
        parsed = urlsplit(url)
        parsed_port = parsed.port
        port = 443 if parsed_port is None else parsed_port
    except ValueError as exc:
        raise WebhookDeliveryError("Webhook URL is invalid") from exc

    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or not 1 <= port <= 65535
    ):
        raise WebhookDeliveryError(
            "Webhook URL must use HTTPS and cannot include credentials"
        )

    addresses = _public_addresses(parsed.hostname, port)
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"

    body = json.dumps(payload, ensure_ascii=True).encode("utf-8")
    last_error: OSError | http.client.HTTPException | None = None

    for address in addresses:
        connection = _PinnedHTTPSConnection(
            parsed.hostname,
            port,
            address,
            WEBHOOK_TIMEOUT_SECONDS,
        )
        try:
            connection.request(
                "POST",
                path,
                body=body,
                headers={
                    "Content-Type": "application/json",
                    "Idempotency-Key": str(payload["notification_id"]),
                    "X-Event-Type": "post.matched",
                },
            )
            response = connection.getresponse()
            if not 200 <= response.status < 300:
                raise WebhookDeliveryError(
                    f"Webhook returned HTTP {response.status}"
                )
            return
        except WebhookDeliveryError:
            raise
        except (OSError, http.client.HTTPException) as exc:
            last_error = exc
        finally:
            connection.close()

    raise WebhookDeliveryError(
        "Webhook request failed or timed out"
    ) from last_error
