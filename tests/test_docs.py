"""The committed source PDFs are real, readable, and all listed in SOURCES.md."""
import logging

import pytest
from pypdf import PdfReader

from ragdoc.config import DOCS_DIR

PDFS = sorted(DOCS_DIR.glob("*.pdf"))
logging.getLogger("pypdf").setLevel(logging.ERROR)


def test_six_documents_present():
    assert len(PDFS) == 6


@pytest.mark.parametrize("pdf", PDFS, ids=lambda p: p.name)
def test_pdf_opens_and_has_text(pdf):
    reader = PdfReader(pdf)
    assert len(reader.pages) > 0
    assert len(reader.pages[0].extract_text() or "") > 100


def test_every_pdf_is_in_sources():
    sources = (DOCS_DIR / "SOURCES.md").read_text(encoding="utf-8")
    for pdf in PDFS:
        assert pdf.name in sources
