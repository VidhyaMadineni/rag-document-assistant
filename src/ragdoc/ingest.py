"""Read PDFs page by page, remove page furniture (headers, footers, page numbers), and split each page into chunks.

Chunks never cross a page boundary, so every answer can cite an exact [document, page].
Run:  python -m ragdoc.ingest      (reads data/docs/*.pdf, writes data/chunks.jsonl)
"""
import json
import logging
import re
from collections import Counter
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from ragdoc.config import CHUNK_OVERLAP, CHUNK_SIZE, CHUNKS_FILE, DOCS_DIR

logging.getLogger("pypdf").setLevel(logging.ERROR)  # font warnings on some government PDFs; text is still fine

# A line repeated on this share of pages, at the top or bottom of the page, is a header/footer (e.g. "Page 3 of 7",
# "THE GAZETTE OF INDIA EXTRAORDINARY"). Content lines can repeat too ("Commission."), so position matters as well.
REPEAT_SHARE = 0.4
EDGE_LINES = 3
MIN_CHUNK_CHARS = 50


def read_pdf_pages(source) -> list[str]:
    """Raw text of every page (index 0 = page 1). source = a file path or an open binary stream (an upload)."""
    return [page.extract_text() or "" for page in PdfReader(source).pages]


def _key(line: str) -> str:
    """Digits replaced, so 'Page 3 of 7' and 'Page 4 of 7' count as the same line."""
    return re.sub(r"\d+", "#", line.strip())


def _lines(text: str) -> list[str]:
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def find_repeated_lines(pages: list[str]) -> set[str]:
    """Keys of lines that sit at the top/bottom of at least REPEAT_SHARE of the pages."""
    if len(pages) < 3:
        return set()
    counts = Counter()
    for text in pages:
        lines = _lines(text)
        edges = lines[:EDGE_LINES] + lines[-EDGE_LINES:]
        counts.update({_key(ln) for ln in edges})
    return {k for k, n in counts.items() if n >= REPEAT_SHARE * len(pages)}


def _mostly_non_latin(line: str) -> bool:
    """The Hindi title lines come out garbled from these PDFs; the English text is complete without them."""
    letters = [c for c in line if c.isalpha()]
    return bool(letters) and sum(ord(c) > 0x24F for c in letters) / len(letters) > 0.5


def clean_page(text: str, repeated: set[str]) -> str:
    lines = _lines(text)
    keep = []
    for i, ln in enumerate(lines):
        at_edge = i < EDGE_LINES or i >= len(lines) - EDGE_LINES
        if at_edge and _key(ln) in repeated:
            continue
        if re.fullmatch(r"[\d\s.\-–]+", ln):  # bare page numbers like "3" or "- 3 -"
            continue
        if _mostly_non_latin(ln):
            continue
        ln = re.sub(r"[.…]{4,}", " ... ", ln)  # table-of-contents dot leaders
        ln = re.sub(r"_{4,}", "____", ln)        # blank lines in forms
        keep.append(re.sub(r"\s+", " ", ln).strip())
    return "\n".join(keep)


def title_from_filename(name: str) -> str:
    """'RBI_KYC_Directions_2025.pdf' -> 'RBI KYC Directions 2025' (shown in citations)."""
    return Path(name).stem.replace("_", " ").replace("-", " ")


def chunk_document(name: str, pages: list[str]) -> list[dict]:
    """Clean every page and split it into chunks with doc/page metadata. Empty pages give no chunks."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    repeated = find_repeated_lines(pages)
    title = title_from_filename(name)
    chunks = []
    for page_no, raw in enumerate(pages, start=1):
        text = clean_page(raw, repeated)
        pieces = [p for p in splitter.split_text(text) if len(p) >= MIN_CHUNK_CHARS]
        for i, piece in enumerate(pieces):
            chunks.append({"id": f"{Path(name).stem}-p{page_no}-c{i}", "doc": name, "title": title,
                           "page": page_no, "text": piece})
    return chunks


def ingest_dir(docs_dir: Path = DOCS_DIR) -> list[dict]:
    chunks = []
    for pdf in sorted(docs_dir.glob("*.pdf")):
        chunks.extend(chunk_document(pdf.name, read_pdf_pages(pdf)))
    return chunks


def write_chunks(chunks: list[dict], path: Path = CHUNKS_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")


def read_chunks(path: Path = CHUNKS_FILE) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    chunks = ingest_dir()
    write_chunks(chunks)
    per_doc = Counter(c["doc"] for c in chunks)
    for doc, n in per_doc.items():
        print(f"{n:>5} chunks  {doc}")
    print(f"{len(chunks):>5} chunks total -> {CHUNKS_FILE}")


if __name__ == "__main__":
    main()
