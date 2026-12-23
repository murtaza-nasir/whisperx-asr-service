"""API_KEY: which requests need a key, and how one without it is answered."""

import asyncio
import io
import logging

import pytest

from app import auth
from test_endpoints_models import client_for  # noqa: F401  (fixture)

KEY = "first-key"


@pytest.fixture
def client(client_for, monkeypatch):  # noqa: F811
    def _make(**env):
        monkeypatch.delenv("API_KEY", raising=False)
        return client_for(PRELOAD_MODEL="", **env)[0]
    return _make


def _audio(field="audio_file"):
    return {field: ("a.wav", io.BytesIO(b"RIFF0000WAVE"), "audio/wav")}


@pytest.mark.parametrize("env", [{}, {"API_KEY": ""}, {"API_KEY": "  "}])
def test_no_key_is_needed_by_default(client, env):
    c = client(**env)
    assert c.post("/asr", files=_audio()).status_code == 200
    assert c.get("/health").json()["capabilities"]["api_key_required"] is False
    assert "securitySchemes" not in c.get("/openapi.json").json().get("components", {})


@pytest.mark.parametrize("headers", [
    {"Authorization": f"Bearer {KEY}"}, {"authorization": f"bearer  {KEY} "},
    {"X-API-Key": KEY}, {"X-API-Key": "second-key"},
    {"Authorization": "Basic abc", "X-API-Key": KEY},
])
def test_a_valid_key_is_accepted_in_either_header(client, headers):
    c = client(API_KEY=f"{KEY}, second-key,")
    assert c.post("/asr", files=_audio(), headers=headers).status_code == 200


@pytest.mark.parametrize("headers", [
    {}, {"Authorization": "Bearer wrong"}, {"Authorization": KEY}, {"X-API-Key": ""},
    {"Authorization": "Bearer "}, {"X-API-Key": f"{KEY}, second-key"},
    {"X-API-Key": "cl\u00e9".encode("utf-8")},
])
def test_other_requests_are_refused(client, headers):
    c = client(API_KEY=f"{KEY},second-key")
    r = c.post("/asr", files=_audio(), headers=headers)
    assert r.status_code == 401
    assert r.headers["WWW-Authenticate"] == "Bearer"
    assert "API key" in r.json()["detail"]


def test_openai_clients_get_the_openai_error(client):
    r = client(API_KEY=KEY).post("/v1/audio/transcriptions", data={"model": "whisper-1"},
                                 files=_audio("file"), headers={"Authorization": "Bearer wrong"})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "invalid_api_key"


def test_every_route_outside_the_open_paths_needs_the_key(client):
    c = client(API_KEY=KEY)
    routes = [(method, path) for path, methods in c.app.openapi()["paths"].items()
              for method in methods]
    protected = [r for r in routes if r[1] not in auth.OPEN_PATHS]
    for method, path in protected:
        assert c.request(method, path.replace("{job_id}", "x")).status_code == 401, path
    assert {p for _, p in protected} >= {
        "/asr", "/jobs", "/jobs/{job_id}", "/jobs/{job_id}/result", "/metrics",
        "/queue-metrics", "/v1/models", "/v1/audio/transcriptions", "/v1/audio/translations"}
    for path in ("/", "/health", "/docs", "/redoc", "/openapi.json"):
        assert c.get(path).status_code == 200, path
    for path in ("/asr/", "/health/x", "/health/../asr", "/unknown"):
        assert c.post(path, files=_audio()).status_code == 401, path
    assert c.get("/health").json()["capabilities"]["api_key_required"] is True


def test_the_docs_offer_the_key_where_it_is_needed(client):
    paths = client(API_KEY=KEY).get("/openapi.json").json()["paths"]
    assert paths["/asr"]["post"]["security"]
    assert "security" not in paths["/health"]["get"]


def test_the_body_of_a_refused_request_is_not_read(monkeypatch):
    monkeypatch.setenv("API_KEY", KEY)
    sent = []

    async def receive():
        raise AssertionError("the body was read")

    async def send(message):
        sent.append(message)

    async def app(scope, receive, send):
        raise AssertionError("the request was passed on")

    asyncio.run(auth.ApiKeyMiddleware(app)(
        {"type": "http", "method": "POST", "path": "/jobs", "headers": [], "client": None},
        receive, send))
    assert sent[0]["status"] == 401


def test_a_setting_without_a_key_stops_the_start(monkeypatch):
    monkeypatch.setenv("API_KEY", " , ")
    with pytest.raises(ValueError, match="holds no key"):
        auth.configured_keys()


def test_keys_are_never_logged(client, caplog):
    with caplog.at_level(logging.DEBUG):
        c = client(API_KEY=KEY)
        c.post("/asr", files=_audio(), headers={"X-API-Key": "wrong-secret"})
        c.post("/asr", files=_audio(), headers={"X-API-Key": KEY})
    assert "is not valid" in caplog.text
    assert KEY not in caplog.text and "wrong-secret" not in caplog.text
    monitored = auth.describe()
    assert KEY not in monitored and "1 key " in monitored
