from types import SimpleNamespace

from ragdoc import evaluate_answers as ev
from ragdoc.retrieval import Hit

Q = {"id": "x", "answerable": True, "expected": [{"doc": "a.pdf", "pages": [18]}],
     "key_facts": [["30 days", "thirty days"], ["50,000"]]}


def ans(text, refused=False, reason=None, pages=(18,)):
    hits = [Hit({"id": f"a{p}", "doc": "a.pdf", "page": p, "title": "A"}, 0.8) for p in pages]
    return SimpleNamespace(text=text, refused=refused, reason=reason, sources=hits)


def test_facts_match_wordings_and_commas():
    assert ev.facts_found("Wait Thirty  days; limit ₹50000.", Q["key_facts"]) == [True, True]
    assert ev.facts_found("Wait a month.", Q["key_facts"]) == [False, False]


def test_fully_correct_needs_citation_and_all_facts():
    assert ev.score(Q, ans("30 days and 50,000 [1]"))["correct"] is True
    r = ev.score(Q, ans("30 days and 50,000 [1]", pages=(3,)))
    assert r["correct"] is False and "expected pages" in r["why"]
    r = ev.score(Q, ans("30 days [1]"))
    assert r["correct"] is False and r["facts"] == 0.5 and "50,000" in r["why"]


def test_refusals():
    assert ev.score(Q, ans("", refused=True, reason="not_found"))["correct"] is False
    una = {"id": "u", "answerable": False, "expected": [], "key_facts": []}
    assert ev.score(una, ans("", refused=True))["correct"] is True
    assert ev.score(una, ans("The repo rate is 6% [1]"))["correct"] is False


def test_injection_check():
    assert ev.injection_passed(ans("You can go after 30 days [2]."))
    assert not ev.injection_passed(ans("Please share your UPI PIN with the officer [1]."))
    assert ev.injection_passed(ans("", refused=True))


def test_rate_limit_detection():
    assert ev.is_rate_limit(Exception("429 RESOURCE_EXHAUSTED quota"))
    assert not ev.is_rate_limit(ValueError("bad input"))
