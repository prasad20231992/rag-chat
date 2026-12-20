"""Streamlit chat front end for the RAG pipeline in rag.py.

Run locally:
    pip install -r requirements.txt
    ant auth login            # or: export ANTHROPIC_API_KEY=...
    streamlit run app.py

On Streamlit Community Cloud, set ANTHROPIC_API_KEY (and optionally APP_PASSWORD)
in the app's Secrets settings. See README.md.
"""

from __future__ import annotations

import hmac
import os

import streamlit as st

from rag import (
    DOCS_DIR,
    BM25Index,
    RAGError,
    answer,
    build_chunks,
    condense,
    load_documents,
)

st.set_page_config(page_title="Ask your documents", page_icon="📚", layout="wide")


def secret(name: str) -> str | None:
    """Read a value from Streamlit secrets (Cloud settings or .streamlit/secrets.toml)."""
    try:
        value = st.secrets.get(name)
    except FileNotFoundError:  # no secrets file at all, e.g. local runs using `ant auth login`
        return None
    return str(value) if value else None


# The Anthropic SDK reads its key from the environment, so copy it over from secrets.
if (api_key := secret("ANTHROPIC_API_KEY")) and not os.environ.get("ANTHROPIC_API_KEY"):
    os.environ["ANTHROPIC_API_KEY"] = api_key
# RAG_LLM: auto (default: Claude, offline fallback), claude, or offline.
if (mode := secret("RAG_LLM")) and not os.environ.get("RAG_LLM"):
    os.environ["RAG_LLM"] = mode


def require_password() -> None:
    """If APP_PASSWORD is set, show a login box until the right password is entered."""
    password = secret("APP_PASSWORD")
    if not password or st.session_state.get("authenticated"):
        return
    st.title("📚 Ask your documents")
    entered = st.text_input("Password", type="password")
    if entered:
        if hmac.compare_digest(entered.encode(), password.encode()):
            st.session_state.authenticated = True
            st.rerun()
        st.error("Wrong password.")
    st.stop()


require_password()


@st.cache_resource(show_spinner="Indexing documents...")
def build_index(docs: tuple[tuple[str, str], ...]) -> BM25Index:
    """Chunk and index the documents. Cached, so it only reruns when the docs change."""
    return BM25Index(build_chunks(dict(docs)))


# --- Sidebar: knowledge base and settings ----------------------------------
with st.sidebar:
    st.header("Knowledge base")
    uploads = st.file_uploader(
        "Add .md or .txt files", type=["md", "txt"], accept_multiple_files=True
    )
    include_samples = st.checkbox(f"Include files from `{DOCS_DIR.name}/`", value=True)

    docs: dict[str, str] = load_documents(DOCS_DIR) if include_samples else {}
    for f in uploads or []:
        docs[f.name] = f.getvalue().decode("utf-8", errors="replace")

    st.header("Settings")
    k = st.slider("Passages to retrieve (k)", min_value=1, max_value=8, value=3)

    if st.button("Clear chat"):
        st.session_state.messages = []

    if docs:
        st.caption(f"{len(docs)} documents loaded:")
        for name in docs:
            st.caption(f"• {name}")

if not docs:
    st.info("Upload a document or include the sample files to get started.")
    st.stop()

index = build_index(tuple(sorted(docs.items())))

# --- Main: chat ---------------------------------------------------------------
st.title("📚 Ask your documents")
st.caption(
    f"{len(index.chunks)} passages indexed. Answers come only from these documents, "
    "with citations like [1]."
)

if "messages" not in st.session_state:
    st.session_state.messages = []


def show_sources(hits: list[dict]) -> None:
    with st.expander(f"Sources ({len(hits)} passages)"):
        for i, hit in enumerate(hits, start=1):
            st.markdown(f"**[{i}] {hit['source']}** · score {hit['score']:.2f}")
            # Escape markdown symbols so "# Title" in a doc shows as plain text, not a heading.
            st.markdown("> " + hit["text"].replace("\n", " ").replace("#", "\\#").replace("*", "\\*"))


def render(msg: dict) -> None:
    if msg.get("kind") == "error":
        st.error(msg["content"])
        return
    if msg.get("kind") == "info":
        st.info(msg["content"])
        return
    if msg.get("search_query"):
        st.caption(f"🔎 Searched for: *{msg['search_query']}*")
    st.markdown(msg["content"])
    if msg.get("note"):
        st.caption(msg["note"])
    if msg.get("hits"):
        show_sources(msg["hits"])


def chat_history() -> list[dict]:
    """Past exchanges to send to Claude: only questions that got a real answer."""
    history, msgs = [], st.session_state.messages
    for q, a in zip(msgs, msgs[1:]):
        if q["role"] == "user" and a["role"] == "assistant" and a.get("kind") == "answer":
            history += [
                {"role": "user", "content": q["content"]},
                {"role": "assistant", "content": a["content"]},
            ]
    return history


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        render(msg)

if question := st.chat_input("Ask a question, or a follow-up", max_chars=2000):
    history = chat_history()  # taken before this question is added
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            # 1. Make follow-ups standalone so the search knows what "it" refers to.
            with st.spinner("Understanding the question..."):
                search_query = condense(question, history)
            # 2. Retrieve passages for the standalone query.
            results = index.search(search_query, k)
            if not results:
                reply = {"kind": "info", "content": "No relevant passages found in the documents."}
            else:
                # 3. Answer with the passages plus the earlier conversation.
                with st.spinner("Writing the answer..."):
                    text, note = answer(question, results, history)
                reply = {
                    "kind": "answer",
                    "content": text,
                    "note": note,
                    "search_query": search_query if search_query != question else None,
                    "hits": [{"source": c.source, "text": c.text, "score": s} for c, s in results],
                }
        except RAGError as e:
            reply = {"kind": "error", "content": str(e)}
        reply["role"] = "assistant"
        render(reply)

    st.session_state.messages.append(reply)
