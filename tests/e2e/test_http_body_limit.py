"""Received-byte limits precede routes, including real loopback chunked HTTP.

DLAB_TEST_HTTP_HOST and DLAB_TEST_HTTP_PORT can isolate the real test listener.
"""

import asyncio
import http.client
import json
import os
import socket
import threading

import pytest
import uvicorn

from delearn.api.http import BoundedBody, create_app
from tests.e2e.support import SECRET, session, setup, submit

pytestmark = pytest.mark.e2e

# Capture before the offline fixture replaces connect. Only the local test
# listener's exact address is permitted by the narrowly scoped client below.
_SOCKET = socket.socket
_CONNECT = socket.socket.connect
ERROR = {"code": "request_too_large", "message": "Завеликий запит."}
TABLES = ("app_sessions", "presentations", "answers", "events", "app_content_jobs", "app_explanations", "llm_calls")


def counts(app):
    with app.store().connection() as db:
        return tuple(db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] for table in TABLES)


def padded(body, size):
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    return b" " * (size - len(raw)) + raw


def chunks(body):
    return iter([body[:4096], body[4096:8192], body[8192:16384], body[16384:]])


@pytest.mark.parametrize("transport", ["fixed", "chunked", "underdeclared"])
@pytest.mark.parametrize("size", [16384, 16385])
def test_asgi_received_body_boundary_and_no_persistent_effects(tmp_path, transport, size):
    app, client, clock, _ = setup(tmp_path / "app.sqlite")
    sid = session(client, "partizip_ii")
    exercise = client.get(f"/sessions/{sid}/next").json()
    answer, answer_body = submit(client, clock, exercise, raw="gemacht")
    assert answer.status_code == 200
    aid = answer.json()["answer_id"]
    targets = [
        ("POST", "/sessions", {}, 201),
        ("POST", "/answers", answer_body, 200),
        ("POST", "/state/replay", {}, 200),
        ("POST", f"/answers/{aid}/explanation", {}, 200),
        ("GET", f"/sessions/{sid}/next", {}, 409),
        ("GET", "/health", {}, 200),
        ("GET", "/", {}, 200),
        ("POST", "/ui/login", {"secret": SECRET}, 200),
    ]
    for method, path, body, expected in targets:
        before = counts(app)
        raw = padded(body, size)
        headers = {"Content-Type": "application/json", "Idempotency-Key": "request"}
        if transport == "underdeclared":
            headers["Content-Length"] = "1"
        response = client.request(method, path, content=raw if transport == "fixed" else chunks(raw), headers=headers)
        if transport == "chunked":
            assert "content-length" not in response.request.headers
            assert response.request.headers["transfer-encoding"] == "chunked"
        if size > 16384:
            assert response.status_code == 413, (path, response.text)
            assert response.json() == ERROR
            assert counts(app) == before
        else:
            assert response.status_code == expected, (path, response.text)
    assert app.store().verify_replay()["equal"]


@pytest.mark.parametrize("headers,expected", [
    ({"Authorization": ""}, 401),
    ({"Origin": "https://foreign.invalid"}, 403),
    ({"Sec-Fetch-Site": "cross-site"}, 403),
])
def test_streamed_body_keeps_auth_and_origin_checks(tmp_path, headers, expected):
    app, client, _, _ = setup(tmp_path / "app.sqlite")
    before = counts(app)
    response = client.post("/sessions", content=chunks(padded({}, 16384)), headers=headers)
    assert response.status_code == expected
    assert counts(app) == before


def test_received_limit_counts_utf8_bytes_not_code_points(tmp_path):
    app, client, _, _ = setup(tmp_path / "app.sqlite")
    # This body is ignored by the route; schema limits cannot mask the byte guard.
    raw = ("я" * 8192).encode("utf-8")
    assert len(raw) == 16384
    assert client.post("/state/replay", content=chunks(raw)).status_code == 200
    response = client.post("/state/replay", content=chunks(raw + b" "))
    assert response.status_code == 413 and response.json() == ERROR


@pytest.mark.parametrize("declared", [None, b"1", b"16385", b"invalid", b"9" * 5000, b"\xb2"])
def test_raw_asgi_chunks_are_bounded_before_downstream_execution(declared):
    called = []
    received = []
    sent = []
    messages = iter([
        {"type": "http.request", "body": b"x" * 8192, "more_body": True},
        {"type": "http.request", "body": b"x" * 8192, "more_body": True},
        {"type": "http.request", "body": b"x", "more_body": True},
        {"type": "http.request", "body": b"never read", "more_body": False},
    ])

    async def receive():
        message = next(messages)
        received.append(message)
        return message

    async def downstream(scope, receive, send):
        called.append(True)

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "headers": [] if declared is None else [(b"content-length", declared)]}
    asyncio.run(BoundedBody(downstream)(scope, receive, send))
    assert not called
    assert len(received) == (3 if declared in {None, b"1"} else 0)
    assert sent[0]["status"] == 413
    assert json.loads(sent[1]["body"]) == ERROR


def test_raw_asgi_replays_exact_bytes_and_passes_lifespan():
    body = []
    scope = {"type": "http", "headers": []}
    messages = iter([{"type": "http.request", "body": b"a" * 8192, "more_body": True}, {"type": "http.request", "body": b"b" * 8192, "more_body": False}])

    async def receive():
        return next(messages)

    async def send(message):
        pass

    async def downstream(scope, receive, send):
        if scope["type"] == "http":
            body.append(await receive())
        else:
            body.append(scope["type"])

    guard = BoundedBody(downstream)
    asyncio.run(guard(scope, receive, send))
    assert body == [{"type": "http.request", "body": b"a" * 8192 + b"b" * 8192, "more_body": False}]
    asyncio.run(guard({"type": "lifespan"}, receive, send))
    assert body[-1] == "lifespan"


def test_real_http_chunked_boundary_before_session_creation(tmp_path):
    app, _, _, _ = setup(tmp_path / "app.sqlite")
    listener = _SOCKET(socket.AF_INET, socket.SOCK_STREAM)
    host = os.environ.get("DLAB_TEST_HTTP_HOST", "127.0.0.1")
    port = int(os.environ.get("DLAB_TEST_HTTP_PORT", "0"))
    listener.bind((host, port))
    listener.listen(16)
    address = listener.getsockname()
    server = uvicorn.Server(uvicorn.Config(create_app(app, SECRET), host=host, log_level="error", access_log=False, loop="asyncio"))
    worker = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    worker.start()

    class LoopbackClientSocket(_SOCKET):
        def connect(self, target):
            assert target == address, "Only the test listener is permitted"
            return _CONNECT(self, target)

    def connect(target, timeout, source_address=None):
        connection = LoopbackClientSocket(socket.AF_INET, socket.SOCK_STREAM)
        connection.settimeout(timeout)
        connection.connect(target)
        return connection

    try:
        for _ in range(500):
            if server.started or not worker.is_alive():
                break
            threading.Event().wait(.01)
        assert server.started
        for size in (16384, 16385):
            before = counts(app)
            connection = http.client.HTTPConnection(*address, timeout=5)
            connection._create_connection = connect
            try:
                connection.request("POST", "/sessions", body=chunks(padded({}, size)), headers={"Host": "localhost", "Authorization": "Bearer " + SECRET, "Content-Type": "application/json", "Transfer-Encoding": "chunked"}, encode_chunked=True)
                response = connection.getresponse()
                body = json.loads(response.read())
                assert response.status == (201 if size == 16384 else 413)
                if size == 16385:
                    assert body == ERROR and counts(app) == before
                else:
                    assert counts(app)[0] == before[0] + 1
            finally:
                connection.close()
    finally:
        server.should_exit = True
        worker.join(10)
        listener.close()
        assert not worker.is_alive()
