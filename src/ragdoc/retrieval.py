"""Find the chunks that answer a question. Four methods, compared by numbers in eval/ (not assumed):

- bm25:   keyword search (exact words like "KYC", "Section 38", "thirty days")
- dense:  meaning search. Every chunk is turned into a 384-number vector by bge-small; the question too; the closest
          vectors win (cosine similarity), stored and searched with Chroma
- hybrid: both lists merged with Reciprocal Rank Fusion: score = sum of 1 / (60 + rank) over the two lists, so a chunk
          ranked high by either method rises, and nobody has to compare BM25 scores with cosine scores
- rerank: hybrid's top candidates re-scored by a cross-encoder that reads question + chunk together (slower, sharper)
"""
import re
import uuid
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from ragdoc.config import (
    COLLECTION,
    DEFAULT_METHOD,
    EMBED_MODEL,
    INDEX_DIR,
    MODELS_DIR,
    QUERY_INSTRUCTION,
    RERANK_MODEL,
    TITLE_IN_EMBEDDING,
)

METHODS = ("bm25", "dense", "hybrid", "rerank")
RRF_K = 60
CANDIDATES = 20  # how many each method passes on to fusion / reranking

STOPWORDS = set("""a an and are as at be by can do does for from has have how i if in is it its may my of on or
shall should so than that the their there these this to under was what when where which who will with within
would you your""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


@dataclass
class Hit:
    chunk: dict
    score: float

    @property
    def cite(self) -> str:
        return f"[{self.chunk['title']}, p.{self.chunk['page']}]"


class BM25Index:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])

    def search(self, query: str, k: int) -> list[Hit]:
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in order if scores[i] > 0]


class Embedder:
    """bge-small through fastembed (ONNX runtime: no PyTorch, ~130 MB model, runs on a laptop CPU)."""

    def __init__(self, model: str = EMBED_MODEL, query_instruction: str = QUERY_INSTRUCTION):
        from fastembed import TextEmbedding
        self.name = model
        self.query_instruction = query_instruction
        self.model = TextEmbedding(model_name=model, cache_dir=str(MODELS_DIR))

    def passages(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self.model.passage_embed(texts)]

    def query(self, text: str) -> list[float]:
        return next(iter(self.model.query_embed(self.query_instruction + text))).tolist()


def _chroma(path=None):
    import chromadb
    from chromadb.config import Settings
    settings = Settings(anonymized_telemetry=False)
    if path is None:
        return chromadb.EphemeralClient(settings=settings)
    return chromadb.PersistentClient(path=str(path), settings=settings)


class DenseIndex:
    """Chroma collection holding one vector per chunk (cosine distance)."""

    def __init__(self, chunks: list[dict], embedder: Embedder, path=INDEX_DIR, rebuild: bool = False,
                 title_in_embedding: bool = TITLE_IN_EMBEDDING, collection: str = COLLECTION):
        self.by_id = {c["id"]: c for c in chunks}
        self.embedder = embedder
        self.title_in_embedding = title_in_embedding
        # The saved index is only reused if it was built the same way from the same chunks; otherwise it is rebuilt.
        signature = f"{embedder.name}|title={title_in_embedding}|n={len(chunks)}|first={chunks[0]['id'] if chunks else ''}"
        client = _chroma(path)
        existing = {c.name if hasattr(c, "name") else c for c in client.list_collections()}
        if collection in existing:
            col = client.get_collection(collection, embedding_function=None)
            if rebuild or (col.metadata or {}).get("signature") != signature or col.count() != len(chunks):
                client.delete_collection(collection)
        self.col = client.get_or_create_collection(collection, metadata={"hnsw:space": "cosine", "signature": signature},
                                                   embedding_function=None)
        if self.col.count() == 0 and chunks:
            self._add(chunks)

    def add(self, chunks: list[dict]) -> None:
        self.by_id.update({c["id"]: c for c in chunks})
        self._add(chunks)

    def embed_text(self, chunk: dict) -> str:
        return f"{chunk['title']}: {chunk['text']}" if self.title_in_embedding else chunk["text"]

    def _add(self, chunks: list[dict], batch: int = 128) -> None:
        for s in range(0, len(chunks), batch):
            part = chunks[s:s + batch]
            self.col.add(ids=[c["id"] for c in part], embeddings=self.embedder.passages([self.embed_text(c) for c in part]),
                         metadatas=[{"doc": c["doc"], "page": c["page"]} for c in part])

    def search(self, query: str, k: int) -> list[Hit]:
        res = self.col.query(query_embeddings=[self.embedder.query(query)], n_results=min(k, self.col.count()))
        return [Hit(self.by_id[i], 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0])]


class Reranker:
    def __init__(self, model: str = RERANK_MODEL):
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        self.model = TextCrossEncoder(model_name=model, cache_dir=str(MODELS_DIR))

    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]:
        scores = list(self.model.rerank(query, [h.chunk["text"] for h in hits]))
        ranked = sorted(zip(hits, scores), key=lambda p: -p[1])[:k]
        return [Hit(h.chunk, float(s)) for h, s in ranked]


def rrf(*ranked_lists: list[Hit], k: int) -> list[Hit]:
    """Reciprocal Rank Fusion. Equal scores keep the order of the FIRST list (the sort is stable)."""
    scores, chunks = {}, {}
    for hits in ranked_lists:
        for rank, h in enumerate(hits, start=1):
            cid = h.chunk["id"]
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank)
            chunks[cid] = h.chunk
    order = sorted(scores, key=lambda c: -scores[c])[:k]
    return [Hit(chunks[c], scores[c]) for c in order]


class Retriever:
    def __init__(self, chunks: list[dict], dense: DenseIndex | None = None, reranker: Reranker | None = None,
                 uploads: DenseIndex | None = None):
        self.bm25 = BM25Index(chunks)
        self.dense = dense
        self.reranker = reranker
        self.uploads = uploads  # PDFs a visitor uploaded: in memory, only in this Retriever, never saved

    @property
    def chunks(self) -> list[dict]:
        return self.bm25.chunks

    def with_uploads(self, new_chunks: list[dict]) -> "Retriever":
        """A NEW retriever = the shared index + these extra chunks. The shared index is never changed, so one
        visitor's upload is never visible to another visitor."""
        if self.dense is None:
            raise RuntimeError("dense index not loaded")
        known = {c["id"] for c in self.chunks}
        new_chunks = [c for c in new_chunks if c["id"] not in known]
        if self.uploads is None:
            uploads = DenseIndex(new_chunks, self.dense.embedder, path=None, rebuild=True,
                                 collection=f"uploads-{uuid.uuid4().hex[:12]}")
        else:
            uploads = self.uploads
            uploads.add(new_chunks)
        return Retriever(self.chunks + new_chunks, self.dense, self.reranker, uploads)

    def _dense(self, query: str, k: int) -> list[Hit]:
        hits = self.dense.search(query, k)
        if self.uploads is not None and self.uploads.col.count():
            hits = sorted(hits + self.uploads.search(query, k), key=lambda h: -h.score)[:k]  # same model -> comparable
        return hits

    def search(self, query: str, k: int = 5, method: str = DEFAULT_METHOD) -> list[Hit]:
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        if method == "bm25":
            return self.bm25.search(query, k)
        if self.dense is None:
            raise RuntimeError("dense index not loaded")
        if method == "dense":
            return self._dense(query, k)
        # Dense goes first so it wins exact ties: customers ask in their own words, not the document's
        # (found by a test: "identity papers ... bank account" tied 1st/2nd vs 2nd/1st, BM25 was fooled by "bank").
        fused = rrf(self._dense(query, CANDIDATES), self.bm25.search(query, CANDIDATES), k=CANDIDATES)
        if method == "hybrid":
            return fused[:k]
        if self.reranker is None:
            raise RuntimeError("reranker not loaded")
        return self.reranker.rerank(query, fused, k)


def load_retriever(with_reranker: bool = True, rebuild: bool = False) -> Retriever:
    """The real retriever over data/chunks.jsonl (ingests the PDFs first if needed)."""
    from ragdoc import ingest
    from ragdoc.config import CHUNKS_FILE
    if not CHUNKS_FILE.exists() or rebuild:
        ingest.write_chunks(ingest.ingest_dir())
    chunks = ingest.read_chunks()
    dense = DenseIndex(chunks, Embedder(), rebuild=rebuild)
    return Retriever(chunks, dense, Reranker() if with_reranker else None)


if __name__ == "__main__":
    import sys
    r = load_retriever(rebuild="--rebuild" in sys.argv)
    q = " ".join(a for a in sys.argv[1:] if a != "--rebuild") or "How many days does the bank have to reply to my complaint?"
    for m in METHODS:
        print(f"\n== {m}")
        for h in r.search(q, 3, m):
            print(f"  {h.score:.3f} {h.cite} {h.chunk['text'][:110]!r}")
