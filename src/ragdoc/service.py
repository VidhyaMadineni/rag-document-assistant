"""The assistant used by both the API and the Streamlit app: loads the index and the LLM once, answers questions,
and turns an uploaded PDF into chunks. Without an LLM key it still works in search-only mode (shows the passages)."""
import io
import re

from ragdoc import ingest
from ragdoc.answer import REFUSAL_TEXT, Answer, answer
from ragdoc.config import ANSWER_K, DEFAULT_METHOD, MIN_SCORE
from ragdoc.llm import available_provider, get_llm

MAX_UPLOAD_MB = 15
SEARCH_ONLY_TEXT = ("No LLM key is configured, so I can't write an answer. These are the most relevant passages "
                    "from the documents:")


class UploadError(ValueError):
    pass


def safe_pdf_name(filename: str) -> str:
    """Keep only a plain file name (no folders, no odd characters), always ending in .pdf."""
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", (filename or "upload").replace("\\", "/").split("/")[-1]).strip("._")
    name = (name or "upload")[:80]
    return name if name.lower().endswith(".pdf") else name + ".pdf"


def chunks_from_upload(filename: str, data: bytes) -> list[dict]:
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise UploadError(f"The PDF is larger than {MAX_UPLOAD_MB} MB.")
    if not data.startswith(b"%PDF"):
        raise UploadError("That file is not a PDF.")
    name = "upload_" + safe_pdf_name(filename)
    try:
        pages = ingest.read_pdf_pages(io.BytesIO(data))
    except Exception as e:  # damaged or encrypted PDF
        raise UploadError(f"Could not read the PDF ({type(e).__name__}).") from e
    chunks = ingest.chunk_document(name, pages)
    if not chunks:
        raise UploadError("No text found in the PDF (is it a scanned image? This app does not do OCR).")
    return chunks


class Assistant:
    def __init__(self, retriever=None, llm=None):
        self._retriever = retriever
        self._llm = llm

    @property
    def retriever(self):
        if self._retriever is None:
            from ragdoc.retrieval import load_retriever
            self._retriever = load_retriever(with_reranker=False)  # dense is the default; rerank didn't earn its cost
        return self._retriever

    @property
    def provider(self) -> str | None:
        return "custom" if self._llm is not None else available_provider()

    def ask(self, question: str, retriever=None, k: int = ANSWER_K) -> Answer:
        retriever = retriever or self.retriever
        if self.provider is None:
            hits = retriever.search(question, k=k, method=DEFAULT_METHOD)
            if not hits or hits[0].score < MIN_SCORE:
                return Answer(question, REFUSAL_TEXT, True, "low_score", hits=hits)
            return Answer(question, SEARCH_ONLY_TEXT, False, "no_llm", sources=hits[:3], hits=hits,
                          source_numbers=list(range(1, len(hits[:3]) + 1)))
        if self._llm is None:
            self._llm = get_llm()
        return answer(question, retriever, self._llm, k=k)
