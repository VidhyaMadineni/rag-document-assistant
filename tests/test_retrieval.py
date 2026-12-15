"""Each retrieval method must put the right chunk first on a tiny 3-chunk corpus.

The dense and rerank tests load the real small models (downloaded once into .models/), so they are marked `models`
and can be skipped with:  pytest -m "not models"
"""
import pytest

from ragdoc.retrieval import BM25Index, DenseIndex, Embedder, Hit, Reranker, Retriever, rrf, tokenize

CHUNKS = [
    {"id": "a-p1-c0", "doc": "a.pdf", "title": "Ombudsman Scheme", "page": 4,
     "text": "If the bank does not reply within thirty days, or the customer is not satisfied with the reply, "
             "the customer may file a complaint with the RBI Ombudsman."},
    {"id": "b-p7-c0", "doc": "b.pdf", "title": "KYC Directions", "page": 7,
     "text": "Officially valid documents for KYC include the passport, driving licence, voter identity card "
             "and the proof of possession of Aadhaar number."},
    {"id": "c-p2-c0", "doc": "c.pdf", "title": "Data Protection Act", "page": 2,
     "text": "A Data Fiduciary shall erase personal data when the Data Principal withdraws consent, "
             "unless retention is required by law."},
]
# Each question is worded differently from the chunk text, so dense search has to match by meaning.
QUESTIONS = [
    ("My bank has ignored my complaint for a month, where can I escalate it?", "a-p1-c0"),
    ("Which identity papers can I show to open a bank account?", "b-p7-c0"),
    ("Can I ask a company to delete my personal information?", "c-p2-c0"),
]


def test_tokenize_drops_stopwords_and_case():
    assert tokenize("What is the KYC rule for a Passport?") == ["kyc", "rule", "passport"]


def test_bm25_finds_exact_terms():
    idx = BM25Index(CHUNKS)
    assert idx.search("passport driving licence", 3)[0].chunk["id"] == "b-p7-c0"
    assert idx.search("Ombudsman thirty days", 3)[0].chunk["id"] == "a-p1-c0"
    assert idx.search("cryptocurrency mining", 3) == []  # no shared word -> no hits, not random ones


def test_rrf_rewards_agreement():
    a, b, c = ({"id": x} for x in "abc")
    fused = rrf([Hit(a, 9), Hit(b, 8)], [Hit(b, 0.9), Hit(c, 0.8)], k=3)
    assert [h.chunk["id"] for h in fused] == ["b", "a", "c"]  # b is in both lists


def test_rrf_tie_goes_to_first_list():
    a, b = {"id": "a"}, {"id": "b"}
    fused = rrf([Hit(b, 1), Hit(a, 1)], [Hit(a, 1), Hit(b, 1)], k=2)
    assert [h.chunk["id"] for h in fused] == ["b", "a"]


def test_cite_format():
    assert Hit(CHUNKS[0], 1.0).cite == "[Ombudsman Scheme, p.4]"


def test_unknown_method_rejected():
    with pytest.raises(ValueError):
        Retriever(CHUNKS).search("x", method="magic")


@pytest.fixture(scope="module")
def retriever():
    return Retriever(CHUNKS, DenseIndex(CHUNKS, Embedder(), path=None), Reranker())


@pytest.mark.models
@pytest.mark.parametrize("method", ["dense", "hybrid", "rerank"])
@pytest.mark.parametrize("question,expected", QUESTIONS)
def test_semantic_methods_rank_right_chunk_first(retriever, method, question, expected):
    hits = retriever.search(question, k=3, method=method)
    assert hits[0].chunk["id"] == expected


@pytest.mark.models
def test_upload_is_only_in_the_new_retriever(retriever):
    upload = {"id": "upload_rules-p1-c0", "doc": "upload_rules.pdf", "title": "upload rules", "page": 1,
              "text": "Pets are allowed in the branch lounge on Sundays only."}
    mine = retriever.with_uploads([upload])
    assert mine.search("Can I bring my dog to the bank?", k=1)[0].chunk["id"] == "upload_rules-p1-c0"
    assert len(mine.chunks) == len(CHUNKS) + 1
    # the shared retriever (other visitors) never sees it
    assert all(h.chunk["id"] != "upload_rules-p1-c0" for h in retriever.search("Can I bring my dog to the bank?", k=3))
    assert len(retriever.chunks) == len(CHUNKS)
