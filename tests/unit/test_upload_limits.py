"""MAX_FILE_SIZE_MB is enforced before the upload body is read, on every
route that accepts one.

The Content-Length check in MaxUploadSizeMiddleware runs before Starlette
parses the multipart body, so an oversized request is refused without its
bytes being received. The routes that take an upload are listed in
request_flow.UPLOAD_PATHS; a route missing from it still gets the streamed
check inside AudioJob.receive, but only after the whole body is read.
"""

import asyncio
import json

import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from app.request_flow import MaxUploadSizeMiddleware, UPLOAD_PATHS

LIMIT_MB = 2
LIMIT_BYTES = LIMIT_MB * 1024 * 1024


def _app(paths=UPLOAD_PATHS):
    """A Starlette app with the middleware and one POST route per path."""

    async def upload(request):
        return JSONResponse({"bytes": len(await request.body())})

    app = Starlette(routes=[Route(path, upload, methods=["POST"]) for path in paths])
    app.add_middleware(MaxUploadSizeMiddleware, max_file_size_mb=LIMIT_MB)
    return app


def _app_for_path(path):
    """``_app`` with the middleware as the app configures it, i.e. covering
    whatever UPLOAD_PATHS says. A path absent from UPLOAD_PATHS is routed
    without the check."""
    return _app(UPLOAD_PATHS + (path,))


async def _post(app, path, body):
    """Send `body` with its Content-Length and report what the app received.

    Returns (status, payload, request messages left unconsumed). Messages are
    handed out one at a time, so a middleware that refuses early leaves them
    all unconsumed.
    """
    sent = []
    pending = []
    half = len(body) // 2
    for piece, more in ((body[:half], True), (body[half:], False)):
        pending.append({"type": "http.request", "body": piece, "more_body": more})

    async def receive():
        return pending.pop(0)

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": "POST", "scheme": "http", "path": path, "raw_path": path.encode(),
        "query_string": b"", "root_path": "", "headers": [
            (b"content-length", str(len(body)).encode()),
            (b"content-type", b"application/octet-stream"),
        ],
        "client": ("127.0.0.1", 1234), "server": ("testserver", 80),
    }
    await app(scope, receive, send)
    start = next(m for m in sent if m["type"] == "http.response.start")
    payload = json.loads(b"".join(m.get("body", b"") for m in sent
                                  if m["type"] == "http.response.body"))
    return start["status"], payload, len(pending)


@pytest.mark.parametrize("path", UPLOAD_PATHS)
def test_an_oversized_upload_is_refused_before_its_body_is_read(path):
    # 8 MB over a 2 MB limit: more than the multipart slack the check allows.
    status, payload, unconsumed = asyncio.run(_post(_app(), path, b"x" * (8 << 20)))
    assert status == 413, payload
    assert unconsumed == 2, "the body was read before the refusal"
    if path.startswith("/v1/"):
        assert payload["error"]["code"] == "file_too_large"
    else:
        assert "File too large" in payload["detail"]


@pytest.mark.parametrize("path", UPLOAD_PATHS)
def test_an_upload_within_the_limit_is_read_and_served(path):
    status, payload, unconsumed = asyncio.run(_post(_app(), path, b"x" * LIMIT_BYTES))
    assert status == 200, payload
    assert payload["bytes"] == LIMIT_BYTES and unconsumed == 0


def test_the_async_jobs_route_refuses_an_oversized_upload_before_reading_it():
    """POST /jobs takes an upload too (serve mode), so it needs the same
    Content-Length check as the three documented endpoints."""
    app = _app_for_path("/jobs")
    status, payload, unconsumed = asyncio.run(_post(app, "/jobs", b"x" * (8 << 20)))
    assert status == 413, payload
    assert unconsumed == 2, "the body was read before the refusal"
    assert "File too large" in payload["detail"]


def test_every_route_that_accepts_an_upload_is_in_upload_paths():
    """A new upload endpoint must join UPLOAD_PATHS, or its oversized requests
    are only refused after the whole body has been received.

    Both entry points are parsed from their source: app.serve_app imports ray,
    which the unit tests do not install.
    """
    import ast
    import os

    app_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))), "app")
    # Routers carry their prefix on APIRouter(prefix=...) or, when mounted,
    # on include_router(..., prefix=...). The decorator path is relative.
    prefixes = {}
    for name in os.listdir(app_dir):
        if not name.endswith(".py"):
            continue
        tree = ast.parse(open(os.path.join(app_dir, name), encoding="utf-8").read())
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue
            value, targets = node.value, [t.id for t in node.targets
                                          if isinstance(t, ast.Name)]
            if not targets:
                continue
            if isinstance(value, ast.Call) and any(
                    k.arg == "prefix" for k in value.keywords):
                prefixes[targets[0]] = next(k.value.value for k in value.keywords
                                            if k.arg == "prefix")
            elif (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
                    and value.func.attr == "include_router" and len(value.args) == 1
                    and isinstance(value.args[0], ast.Name)):
                mounted = next((k.value.value for k in value.keywords
                                if k.arg == "prefix"), "")
                if mounted:
                    prefixes[value.args[0].id] = mounted + prefixes.get(
                        value.args[0].id, "")

    routes = set()
    for name in ("main.py", "openai_compat.py", "serve_app.py"):
        tree = ast.parse(open(os.path.join(app_dir, name), encoding="utf-8").read())
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            params = node.args.args + node.args.kwonlyargs
            if not any(p.annotation is not None
                       and "UploadFile" in ast.unparse(p.annotation) for p in params):
                continue
            for decorator in node.decorator_list:
                if not isinstance(decorator, ast.Call):
                    continue
                # @app.post("/path") / @router.post("/path", ...)
                if (isinstance(decorator.func, ast.Attribute)
                        and decorator.func.attr == "post" and decorator.args
                        and isinstance(decorator.args[0], ast.Constant)):
                    prefix = prefixes.get(getattr(decorator.func.value, "id", ""), "")
                    routes.add(prefix + decorator.args[0].value)
    assert routes, "no upload routes found; the check below would be vacuous"
    missing = routes - set(UPLOAD_PATHS)
    assert not missing, f"upload routes missing from UPLOAD_PATHS: {sorted(missing)}"
