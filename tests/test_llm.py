import pytest

from ragdoc import llm


@pytest.fixture
def no_keys(monkeypatch):
    for k in ("GROQ_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(k, raising=False)


def test_no_key_means_no_provider(no_keys):
    assert llm.available_provider() is None
    with pytest.raises(llm.NoLLMConfigured):
        llm.get_llm()


def test_groq_wins_when_both_are_set(no_keys, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    monkeypatch.setenv("GEMINI_API_KEY", "y")
    assert llm.available_provider() == "groq"


def test_gemini_key_name_is_accepted(no_keys, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "y")
    assert llm.available_provider() == "gemini"
