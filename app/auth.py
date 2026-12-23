"""
Optional API key, the same in simple and Ray Serve mode.

With API_KEY set, a key is required for every path outside OPEN_PATHS. An
endpoint added later is therefore protected by default. The key is checked
before the request body is read.

No ML imports.
"""

import hmac
import logging
import os
from typing import List, Optional

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

logger = logging.getLogger(__name__)

# / and /health are open for the container health check, the watchdog and
# clients that check the capabilities. The documentation pages contain no data.
OPEN_PATHS = frozenset({
    "/", "/health", "/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json",
})


def configured_keys() -> List[str]:
    """The comma-separated keys in API_KEY; an empty list when API_KEY is not set."""
    raw = (os.getenv("API_KEY") or "").strip()
    keys = [key.strip() for key in raw.split(",") if key.strip()]
    if raw and not keys:
        raise ValueError("API_KEY contains only commas. Enter a key, or leave API_KEY empty to run without a key.")
    return keys


def api_key_required() -> bool:
    return bool(configured_keys())


def describe() -> str:
    """Text for the startup log. The keys are not included."""
    count = len(configured_keys())
    if not count:
        return "not set, requests are accepted without a key"
    return f"required ({count} {'key' if count == 1 else 'keys'} configured)"


def _sent_keys(scope: Scope) -> List[bytes]:
    """The keys in the Authorization (Bearer) and X-API-Key headers."""
    sent = []
    for name, value in scope.get("headers") or []:
        if name == b"x-api-key":
            sent.append(value.strip())
        elif name == b"authorization":
            scheme, _, key = value.strip().partition(b" ")
            if scheme.lower() == b"bearer":
                sent.append(key.strip())
    return [key for key in sent if key]


class ApiKeyMiddleware:
    """Refuse requests without a valid key with 401 when API_KEY is set."""

    def __init__(self, app: ASGIApp):
        self.app = app
        # The keys are read here because the arguments of a middleware are
        # pickled with the app in Ray Serve mode.
        self.keys = [key.encode() for key in configured_keys()]

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if not self.keys or scope["type"] != "http" or scope["path"] in OPEN_PATHS:
            await self.app(scope, receive, send)
            return
        sent = _sent_keys(scope)
        matches = [hmac.compare_digest(given, key) for given in sent for key in self.keys]
        if any(matches):
            await self.app(scope, receive, send)
            return
        client = (scope.get("client") or ("unknown",))[0]
        logger.warning(f"Refused {scope['method']} {scope['path']!r} from {client}: "
                       f"{'the API key is not valid' if sent else 'no API key was sent'}")
        await self._refuse(scope, bool(sent))(scope, receive, send)

    @staticmethod
    def _refuse(scope: Scope, key_sent: bool) -> JSONResponse:
        if key_sent:
            message = "The API key is not valid."
        else:
            message = ("An API key is required. Send the key in the header "
                       "'Authorization: Bearer <key>' or 'X-API-Key: <key>'.")
        if scope["path"].startswith("/v1/"):
            content = {"error": {"message": message, "type": "invalid_request_error",
                                 "param": None, "code": "invalid_api_key"}}
        else:
            content = {"detail": message}
        return JSONResponse(status_code=401, content=content,
                            headers={"WWW-Authenticate": "Bearer", "Connection": "close"})


def add_to_docs(app) -> None:
    """Add the key and the Authorize button to the API documentation."""
    if not api_key_required():
        return
    plain = app.openapi

    def openapi():
        schema = plain()
        schema.setdefault("components", {})["securitySchemes"] = {
            "API key": {"type": "http", "scheme": "bearer"}}
        for path, methods in schema.get("paths", {}).items():
            if path not in OPEN_PATHS:
                for operation in methods.values():
                    operation["security"] = [{"API key": []}]
        return schema

    app.openapi = openapi
