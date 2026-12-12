import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


class ApiError(RuntimeError):
    pass


def api_request(
    base_url: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
) -> Any:
    try:
        base = urlsplit(base_url)
    except ValueError as exc:
        raise ApiError("FastAPI base URL is invalid") from exc
    if (
        base.scheme not in ("http", "https")
        or not base.hostname
        or base.username is not None
        or base.password is not None
        or base.query
        or base.fragment
    ):
        raise ApiError("FastAPI base URL must be a valid HTTP(S) URL")

    headers = {"Accept": "application/json"}
    body = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(payload).encode("utf-8")

    request = Request(
        f"{base_url.rstrip('/')}{path}",
        data=body,
        headers=headers,
        method=method,
    )
    try:
        with urlopen(request, timeout=15) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        response_body = exc.read().decode("utf-8", errors="replace")
        try:
            error_payload = json.loads(response_body)
        except json.JSONDecodeError:
            detail = response_body or exc.reason
        else:
            if isinstance(error_payload, dict):
                detail = error_payload.get("detail", response_body)
            else:
                detail = error_payload
        raise ApiError(f"API returned HTTP {exc.code}: {detail}") from exc
    except (TimeoutError, URLError) as exc:
        raise ApiError(f"Could not reach the FastAPI service: {exc}") from exc
