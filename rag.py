"""A simple, dependency-light RAG (Retrieval-Augmented Generation) pipeline.

Pipeline:  load docs -> chunk -> index (BM25) -> retrieve top-k -> prompt Claude -> answer with citations

Usage:
    pip install anthropic
    export ANTHROPIC_API_KEY=...          # or: ant auth login
    python rag.py "How much is the home office stipend?"
    python rag.py --retrieve-only "Which planet is hottest?"   # no API call
"""

from __future__ import annotations

import argparse
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

DOCS_DIR = Path(__file__).parent / "docs"
MODEL = "claude-opus-5-5"          # answers questions
REWRITE_MODEL = "claude-haiku-5-5"  # rewrites follow-ups into search queries: a simple task, so the cheaper, faster model


# ---------------------------------------------------------------------------
# 1. Loading & chunking
# ---------------------------------------------------------------------------
@dataclass
class Chunk:
    id: int
    source: str
    text: str


def load_documents(folder: Path) -> dict[str, str]:
    """Read every .md / .txt file in the folder."""
    return {
        p.name: p.read_text(encoding="utf-8")
        for p in sorted(folder.iterdir())
        if p.suffix in {".md", ".txt"}
    }


def chunk_document(text: str, max_words: int = 80, overlap: int = 15) -> list[str]:
    """Split on paragraphs, then pack paragraphs into ~max_words windows.

    Overlap carries the tail of one chunk into the next so a fact that
    straddles a boundary is still retrievable.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, current = [], []
    for para in paragraphs:
        words = para.split()
        if current and len(current) + len(words) > max_words:
            chunks.append(" ".join(current))
            current = current[-overlap:]
        current.extend(words)
    if current:
        chunks.append(" ".join(current))
    return chunks


def build_chunks(docs: dict[str, str]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for source, text in docs.items():
        for piece in chunk_document(text):
            chunks.append(Chunk(id=len(chunks), source=source, text=piece))
    return chunks


# ---------------------------------------------------------------------------
# 2. Indexing & retrieval (BM25 keyword ranking, pure Python)
# ---------------------------------------------------------------------------
STOPWORDS = set(
    "a an and are as at be by for from has have how in is it its of on or that "
    "the to was what when where which who why with this these do does i my much many".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.tfs = [Counter(tokenize(c.text)) for c in chunks]
        self.lengths = [sum(tf.values()) for tf in self.tfs]
        self.avg_len = sum(self.lengths) / max(len(self.lengths), 1)
        df = Counter(term for tf in self.tfs for term in tf)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        q_terms = tokenize(query)
        scored = []
        for chunk, tf, length in zip(self.chunks, self.tfs, self.lengths):
            score = 0.0
            for term in q_terms:
                if term not in tf:
                    continue
                f = tf[term]
                norm = f + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                score += self.idf[term] * f * (self.k1 + 1) / norm
            if score > 0:
                scored.append((chunk, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]


# ---------------------------------------------------------------------------
# 3. Augmentation & generation
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You answer questions using only the numbered context passages provided. "
    "Cite the passages you use inline like [1] or [2]. If the context does not "
    "contain the answer, say you don't know based on the provided documents. "
    "Earlier turns are conversation history for resolving follow-up questions; "
    "citation numbers always refer to the passages in the latest message."
)

REWRITE_SYSTEM = (
    "Rewrite the user's follow-up question as a standalone search query that can be "
    "understood without the conversation: replace pronouns and vague references with "
    "the things they refer to. If the question already stands alone, return it "
    "unchanged. Reply with the rewritten question only."
)

# How many past messages (user + assistant) are sent along. 6 = the last 3 exchanges.
MAX_HISTORY_MESSAGES = 6

# A conversation turn, in the Messages API format: {"role": "user"|"assistant", "content": str}
History = list[dict[str, str]]


class RAGError(Exception):
    """A user-presentable failure of a Claude call (auth, rate limit, refusal, ...)."""


def build_prompt(question: str, hits: list[tuple[Chunk, float]]) -> str:
    context = "\n\n".join(
        f"[{i}] (source: {chunk.source})\n{chunk.text}"
        for i, (chunk, _) in enumerate(hits, start=1)
    )
    return f"<context>\n{context}\n</context>\n\nQuestion: {question}"


def recent_history(history: History | None) -> History:
    """Keep the last few exchanges, starting on a user turn as the API requires."""
    recent = list(history or [])[-MAX_HISTORY_MESSAGES:]
    while recent and recent[0]["role"] != "user":
        recent.pop(0)
    return recent


def call_claude(
    system: str, messages: History, max_tokens: int = 16000, model: str = MODEL
) -> str:
    """One Messages API call; returns the text or raises RAGError with a readable message."""
    import anthropic

    try:
        client = anthropic.Anthropic()  # API key / `ant auth login` profile from the environment
        response = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            output_config={"effort": "low"},  # short, grounded Q&A doesn't need deep thinking
            system=system,
            messages=messages,
        )
    except TypeError:  # raised by the SDK when no credentials are configured at all
        raise RAGError("No credentials found: set ANTHROPIC_API_KEY or run `ant auth login`.")
    except anthropic.AuthenticationError:
        raise RAGError("Authentication failed: set ANTHROPIC_API_KEY or run `ant auth login`.")
    except anthropic.RateLimitError:
        raise RAGError("Rate limited by the API; try again shortly.")
    except anthropic.APIStatusError as e:
        raise RAGError(f"API error {e.status_code}: {e.message}")
    except anthropic.APIConnectionError:
        raise RAGError("Could not reach the Claude API.")

    if response.stop_reason == "refusal":
        raise RAGError("The model declined to answer this question.")
    return "".join(block.text for block in response.content if block.type == "text")


def condense_question(question: str, history: History | None) -> str:
    """Turn a follow-up ("what about receipts?") into a standalone search query.

    Retrieval only sees the query, so it needs the topic spelled out. With no
    history the question is returned as-is and no API call is made.
    """
    recent = recent_history(history)
    if not recent:
        return question
    transcript = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in recent)
    rewritten = call_claude(
        REWRITE_SYSTEM,
        [{
            "role": "user",
            "content": f"<conversation>\n{transcript}\n</conversation>\n\n"
                       f"Follow-up question: {question}",
        }],
        max_tokens=2000,
        model=REWRITE_MODEL,
    ).strip()
    return rewritten or question


def answer_question(
    question: str, hits: list[tuple[Chunk, float]], history: History | None = None
) -> str:
    """Answer from the retrieved passages, with earlier turns included as context."""
    messages = recent_history(history) + [
        {"role": "user", "content": build_prompt(question, hits)}
    ]
    return call_claude(SYSTEM_PROMPT, messages)


def generate_answer(question: str, hits: list[tuple[Chunk, float]]) -> str:
    """Single-question helper for the CLI: returns the answer or the error text."""
    try:
        return answer_question(question, hits)
    except RAGError as e:
        return str(e)


# ---------------------------------------------------------------------------
# 4. Wire it together
# ---------------------------------------------------------------------------
class RAGPipeline:
    def __init__(self, docs_dir: Path = DOCS_DIR):
        self.chunks = build_chunks(load_documents(docs_dir))
        self.index = BM25Index(self.chunks)

    def retrieve(self, question: str, k: int = 3):
        return self.index.search(question, k)

    def ask(self, question: str, k: int = 3) -> str:
        hits = self.retrieve(question, k)
        if not hits:
            return "No relevant documents found."
        return generate_answer(question, hits)


def main() -> None:
    parser = argparse.ArgumentParser(description="Simple RAG over ./docs")
    parser.add_argument("question")
    parser.add_argument("-k", type=int, default=3, help="number of chunks to retrieve")
    parser.add_argument("--retrieve-only", action="store_true", help="skip the LLM call")
    args = parser.parse_args()

    rag = RAGPipeline()
    print(f"Indexed {len(rag.chunks)} chunks.\n\nRetrieved:")
    hits = rag.retrieve(args.question, args.k)
    for i, (chunk, score) in enumerate(hits, start=1):
        print(f"  [{i}] {chunk.source}  score={score:.2f}  {chunk.text[:70]}...")
    if args.retrieve_only:
        return
    print("\nAnswer:\n" + (generate_answer(args.question, hits) if hits else "No relevant documents found."))


if __name__ == "__main__":
    main()
