import pytest
from fastapi.testclient import TestClient

from ragbot.api import create_app
from ragbot.config import ConfigError
from tests.unit.test_api import FakeRag


@pytest.mark.parametrize("size", [4095, 4096, 4097, 50_000])
def test_question_limit(size):
    response = TestClient(create_app(FakeRag())).post("/ask", json={"question": "a" * size})
    if size <= 4096:
        assert response.status_code == 200
    else:
        assert response.status_code == 422
        assert response.json() == {"code": "invalid_request"}


@pytest.mark.parametrize("size", [65535, 65536, 65537])
@pytest.mark.parametrize("stream", [False, True])
def test_body_limit(size, stream):
    body = b'{"question":"hi"}'.ljust(size)
    response = TestClient(create_app(FakeRag())).post(
        "/ask", content=iter([body[:200], body[200:]]) if stream else body,
        headers={"Content-Type": "application/json"},
    )
    if size <= 65536:
        assert response.status_code == 200
    else:
        assert response.status_code == 413
        assert response.json() == {"code": "body_too_large"}


def test_declared_size_and_deep_json():
    client = TestClient(create_app(FakeRag()))
    assert client.post("/ask", json={"question": "hi"}, headers={"Content-Length": "65537"}).status_code == 413
    response = client.post("/ask", content=b"[" * 5000 + b"]" * 5000, headers={"Content-Type": "application/json"})
    assert response.status_code in (400, 422)
    assert response.json() == {"code": "invalid_request"}


@pytest.mark.parametrize("error,status,code", [(ConfigError, 400, "configuration_error"), (RuntimeError, 500, "ask_failed")])
def test_private_error(error, status, code, monkeypatch, caplog):
    async def fail(*args, **kwargs):
        raise error("private canary")

    rag = FakeRag()
    monkeypatch.setattr(rag.answerer, "ask", fail)
    response = TestClient(create_app(rag)).post("/ask", json={"question": "hi"})
    assert response.status_code == status
    assert response.json() == {"code": code}
    assert "private canary" not in caplog.text
