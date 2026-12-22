from fastapi.testclient import TestClient

from ragbot.answering.service import Answer
from ragbot.api import create_app
from ragbot.retriever import RetrievedChunk


class FakeAnswerer:
    async def ask(self, question, session_id=None, collection=None, top_k=None, mode=None):
        chunk = RetrievedChunk("body", 0.9, {"file_path": "a.txt"}, "n1", "main")
        return Answer(f"echo: {question}", [chunk], [], mode or "agent", session_id)


class FakeRag:
    answerer = FakeAnswerer()


def test_ask_and_health():
    c = TestClient(create_app(FakeRag()))
    assert c.get("/health").json() == {"status": "ok"}
    r = c.post("/ask", json={"question": "hi", "mode": "query"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "echo: hi" and body["mode"] == "query"
    assert body["sources"][0]["source"] == "a.txt"
    assert c.post("/ask", json={"question": "hi", "include_sources": False}).json()["sources"] == []
    assert c.post("/ask", json={"question": ""}).status_code == 422
