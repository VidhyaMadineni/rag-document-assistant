"""API and service layer, with a fake retriever and a scripted fake LLM (no models, no key, no network)."""
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from ragdoc import api
from ragdoc.retrieval import Hit
from ragdoc.service import Assistant, UploadError, chunks_from_upload, safe_pdf_name

CHUNK = {"id": "s-p18-c0", "doc": "Scheme.pdf", "title": "Scheme", "page": 18,
         "text": "A complaint can go to the Ombudsman if the bank does not reply within 30 days."}


class FakeRetriever:
    def __init__(self, chunks, score=0.75):
        self.chunks, self.score = chunks, score

    def search(self, question, k=5, method="dense"):
        return [Hit(c, self.score) for c in self.chunks[:k]]

    def with_uploads(self, new_chunks):
        return FakeRetriever(self.chunks + new_chunks, self.score)


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply

    def invoke(self, messages):
        return SimpleNamespace(content=self.reply)


@pytest.fixture
def client():
    def make(reply="The bank has 30 days to reply [1].", score=0.75):
        assistant = Assistant(retriever=FakeRetriever([CHUNK], score), llm=FakeLLM(reply))
        api.app.dependency_overrides[api.get_assistant] = lambda: assistant
        return TestClient(api.app)
    yield make
    api.app.dependency_overrides.clear()


def test_health(client):
    r = client().get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok", "chunks": 1, "llm": "custom"}


def test_ask_returns_answer_and_sources(client):
    r = client().post("/ask", json={"question": "When can I go to the Ombudsman?"})
    body = r.json()
    assert r.status_code == 200 and body["refused"] is False
    assert body["sources"] == [{"n": 1, "title": "Scheme", "doc": "Scheme.pdf", "page": 18, "text": CHUNK["text"]}]


def test_source_numbers_match_the_answer_text(client):
    second = dict(CHUNK, id="s-p6-c0", page=6, text="Compensation up to 30 lakh.")
    assistant = Assistant(retriever=FakeRetriever([CHUNK, second]), llm=FakeLLM("Up to 30 lakh [2]; reply in 30 days [1]."))
    api.app.dependency_overrides[api.get_assistant] = lambda: assistant
    body = TestClient(api.app).post("/ask", json={"question": "How much compensation?"}).json()
    assert [(s["n"], s["page"]) for s in body["sources"]] == [(2, 6), (1, 18)]


def test_ask_refusal(client):
    body = client(reply="NOT_FOUND").post("/ask", json={"question": "What is the repo rate?"}).json()
    assert body["refused"] is True and body["reason"] == "not_found" and body["sources"] == []


def test_ask_rejects_empty_or_huge_question(client):
    c = client()
    assert c.post("/ask", json={"question": "  "}).status_code == 422
    assert c.post("/ask", json={"question": "x" * 501}).status_code == 422


def test_ingest_pdf_and_reject_non_pdf(client, fixture_pdf):
    c = client()
    r = c.post("/ingest", files={"file": ("my rules.pdf", fixture_pdf.read_bytes(), "application/pdf")})
    assert r.status_code == 200 and r.json() == {"doc": "upload_my_rules.pdf", "chunks": 2}
    assert c.get("/health").json()["chunks"] == 3
    bad = c.post("/ingest", files={"file": ("notes.pdf", b"hello, not a pdf", "application/pdf")})
    assert bad.status_code == 400 and "not a PDF" in bad.json()["detail"]


def test_safe_pdf_name():
    assert safe_pdf_name("../../etc/passwd") == "passwd.pdf"
    assert safe_pdf_name(r"C:\Users\me\My Bank Rules (2026).pdf") == "My_Bank_Rules_2026_.pdf"
    assert safe_pdf_name("") == "upload.pdf"


def test_upload_without_text_is_rejected(tmp_path):
    from tests.conftest import make_pdf
    with pytest.raises(UploadError, match="No text"):
        chunks_from_upload("blank.pdf", make_pdf([[]]))


def test_search_only_mode_without_key(monkeypatch):
    for k in ("GROQ_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    a = Assistant(retriever=FakeRetriever([CHUNK])).ask("When can I go to the Ombudsman?")
    assert a.reason == "no_llm" and not a.refused and a.sources[0].chunk["page"] == 18
    off_topic = Assistant(retriever=FakeRetriever([CHUNK], score=0.4)).ask("How do I bake a cake?")
    assert off_topic.refused and off_topic.reason == "low_score"
