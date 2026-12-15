import logging

from pypdf import PdfReader

from ragdoc import evaluate
from ragdoc.config import DOCS_DIR
from ragdoc.retrieval import Hit

logging.getLogger("pypdf").setLevel(logging.ERROR)


def test_golden_set_shape():
    golden = evaluate.load_golden()
    assert len(golden) == 30
    assert sum(q["answerable"] for q in golden) == 24
    assert len({q["id"] for q in golden}) == 30
    for q in golden:
        assert q["question"].strip().endswith("?")
        if q["answerable"]:
            assert q["expected"] and q["key_facts"]
        else:
            assert not q["expected"]


def test_golden_pages_exist_in_the_documents():
    page_counts = {p.name: len(PdfReader(p).pages) for p in DOCS_DIR.glob("*.pdf")}
    for q in evaluate.load_golden():
        for e in q["expected"]:
            assert e["doc"] in page_counts, (q["id"], e["doc"])
            assert all(1 <= p <= page_counts[e["doc"]] for p in e["pages"]), q["id"]


def _hit(doc, page):
    return Hit({"id": f"{doc}{page}", "doc": doc, "page": page, "title": doc}, 1.0)


def test_rank_and_metrics():
    expected = [{"doc": "a.pdf", "pages": [3, 4]}]
    assert evaluate.first_relevant_rank([_hit("a.pdf", 1), _hit("b.pdf", 3), _hit("a.pdf", 4)], expected) == 3
    assert evaluate.first_relevant_rank([_hit("b.pdf", 3)], expected) is None
    m = evaluate.summarize([1, 3, None, 2], k=5)
    assert m["hit@1"] == 0.25 and m["hit@3"] == 0.75 and m["hit@5"] == 0.75
    assert abs(m["MRR"] - (1 + 1 / 3 + 1 / 2) / 4) < 1e-9
