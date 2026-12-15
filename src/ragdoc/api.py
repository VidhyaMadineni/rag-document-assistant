"""HTTP API.  Run:  uvicorn ragdoc.api:app --port 8000      Docs: http://localhost:8000/docs

GET  /health   status, number of chunks, which LLM provider is configured
POST /ask      {"question": "..."} -> answer, refused, reason, sources [{n, title, doc, page, text}]
POST /ingest   a PDF file -> its chunks are added for THIS API process only (not saved; restart = original documents)
"""
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from ragdoc import __version__
from ragdoc.service import Assistant, UploadError, chunks_from_upload

app = FastAPI(title="RAG Document Assistant", version=__version__,
              description="Answers bank customers' questions from RBI, SEBI and Government of India documents, "
                          "with page citations, or says it is not in the documents.")


@lru_cache(maxsize=1)
def get_assistant() -> Assistant:
    return Assistant()


class AskIn(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class Source(BaseModel):
    n: int
    title: str
    doc: str
    page: int
    text: str


class AskOut(BaseModel):
    answer: str
    refused: bool
    reason: str | None
    sources: list[Source]


AssistantDep = Annotated[Assistant, Depends(get_assistant)]


@app.get("/health")
def health(assistant: AssistantDep):
    return {"status": "ok", "chunks": len(assistant.retriever.chunks), "llm": assistant.provider}


@app.post("/ask", response_model=AskOut)
def ask(body: AskIn, assistant: AssistantDep):
    a = assistant.ask(body.question.strip())
    # n = the number used in the answer text, so "[3]" in the answer is the source with n == 3
    sources = [Source(n=n, title=h.chunk["title"], doc=h.chunk["doc"], page=h.chunk["page"], text=h.chunk["text"])
               for n, h in zip(a.source_numbers, a.sources, strict=True)]
    return AskOut(answer=a.text, refused=a.refused, reason=a.reason, sources=sources)


@app.post("/ingest")
async def ingest_pdf(file: Annotated[UploadFile, File()], assistant: AssistantDep):
    try:
        chunks = chunks_from_upload(file.filename or "upload.pdf", await file.read())
    except UploadError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    assistant._retriever = assistant.retriever.with_uploads(chunks)
    return {"doc": chunks[0]["doc"], "chunks": len(chunks)}
