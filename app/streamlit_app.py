"""Streamlit app: a bank customer asks a question, gets a short answer with [n] citations and the exact passages
(document + page), or an honest "not in these documents".   Run:  streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # Streamlit Cloud does not install the package

from ragdoc.config import DOCS_DIR  # noqa: E402
from ragdoc.ingest import title_from_filename  # noqa: E402
from ragdoc.service import MAX_UPLOAD_MB, Assistant, UploadError, chunks_from_upload  # noqa: E402

st.set_page_config(page_title="Ask the Banking Rules", page_icon="📄", layout="centered")

EXAMPLES = [
    "My bank hasn't replied to my complaint for a month. Can I go to the RBI Ombudsman?",
    "Someone made a payment from my account that I didn't make. Will I lose the money?",
    "How often does my bank make me update my KYC?",
    "What is the RBI repo rate right now?",  # not in the documents: shows an honest refusal
]


@st.cache_resource(show_spinner="Loading the documents (the first start builds the search index, about 2 minutes)...")
def get_assistant() -> Assistant:
    assistant = Assistant()
    _ = assistant.retriever  # load the index now, not on the first question
    return assistant


def set_question(q: str) -> None:
    st.session_state["question"] = q


assistant = get_assistant()
state = st.session_state
state.setdefault("question", "")
state.setdefault("uploaded", [])  # names of this visitor's PDFs
retriever = state.get("retriever", assistant.retriever)  # this visitor's own copy once they upload something

# ---------- sidebar: what is inside, and uploads ----------
with st.sidebar:
    st.header("Documents searched")
    for pdf in sorted(DOCS_DIR.glob("*.pdf")):
        st.markdown(f"- {title_from_filename(pdf.name)}")
    st.caption("Official copies from rbi.org.in, sebi.gov.in, meity.gov.in and consumeraffairs.gov.in "
               "(see data/docs/SOURCES.md). Rules change: check the source before acting.")

    st.header("Add your own PDF")
    st.caption(f"Up to {MAX_UPLOAD_MB} MB, text PDFs only. It stays in your session and is never saved.")
    up = st.file_uploader("PDF", type=["pdf"], label_visibility="collapsed")
    if up is not None and up.name not in state["uploaded"]:
        try:
            with st.spinner(f"Reading {up.name}..."):
                chunks = chunks_from_upload(up.name, up.getvalue())
                state["retriever"] = retriever.with_uploads(chunks)
                retriever = state["retriever"]
            state["uploaded"].append(up.name)
            st.success(f"Added {up.name}: {len(chunks)} passages.")
        except UploadError as e:
            st.error(str(e))
    for name in state["uploaded"]:
        st.markdown(f"- {name} (yours)")

# ---------- main ----------
st.title("Ask the Banking Rules")
st.write("Questions about bank complaints, KYC, fraud, lockers, mutual funds, your personal data and consumer "
         "complaints in India. Every answer cites the document and page it came from.")
if assistant.provider is None:
    st.info("No LLM key is configured here, so the app shows the most relevant passages instead of a written answer.")

st.caption("Try one:")
for i, q in enumerate(EXAMPLES):
    st.button(q, key=f"ex{i}", on_click=set_question, args=(q,), use_container_width=True)

with st.form("ask"):
    question = st.text_input("Your question", key="question", max_chars=500,
                             placeholder="e.g. How long does the bank have to settle a claim after a death?")
    submitted = st.form_submit_button("Ask", type="primary")

if (submitted or question) and len(question.strip()) >= 3:
    with st.spinner("Searching the documents..."):
        a = assistant.ask(question.strip(), retriever=retriever)
    if a.refused:
        st.warning(a.text)
    elif a.reason in ("no_llm", "llm_error"):
        st.info(a.text)
    else:
        st.markdown(a.text)

    if a.sources:
        st.subheader("Sources")
        for n, h in zip(a.source_numbers, a.sources, strict=True):
            with st.expander(f"[{n}] {h.chunk['title']}, page {h.chunk['page']}"):
                st.write(h.chunk["text"])
    elif a.refused and a.reason != "low_score" and a.hits:
        with st.expander("Closest passages found (they did not answer the question)"):
            for h in a.hits[:3]:
                st.markdown(f"**{h.chunk['title']}, page {h.chunk['page']}**")
                st.write(h.chunk["text"][:400] + ("..." if len(h.chunk["text"]) > 400 else ""))

st.divider()
st.caption("A portfolio project. Not legal or financial advice. Answers come only from the listed documents.")
