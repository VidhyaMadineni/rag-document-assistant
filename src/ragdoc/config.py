"""Project paths and settings in one place."""
import os
from pathlib import Path

# Windows without Developer Mode can't make symlinks; the model cache still works, so hide the warning.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
DOCS_DIR = DATA / "docs"            # source PDFs (committed) + SOURCES.md
INDEX_DIR = DATA / "index"          # Chroma vector store (built by ingest, not committed)
CHUNKS_FILE = DATA / "chunks.jsonl"  # every chunk with its document and page (input for BM25 and the eval)

# Chunking: ~800 characters with overlap, so a sentence cut at a boundary still appears whole in one chunk.
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

# Embeddings: small English model, runs on CPU through ONNX (fastembed), no PyTorch needed.
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
# bge v1.5 suggests this instruction in front of short search queries (fastembed does not add it). Tested 15 Dec on the
# golden set (eval/EXPERIMENTS.md): it made dense retrieval one question worse, so it is OFF.
BGE_INSTRUCTION = "Represent this sentence for searching relevant passages: "
QUERY_INSTRUCTION = ""
# Embed each chunk as "<document title>: <text>" so a chunk carries which document it comes from (+1 question, kept).
TITLE_IN_EMBEDDING = True
# Cross-encoder for optional reranking (80 MB, Apache-2.0). Larger rerankers (1-2 GB) don't fit free hosting.
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
MODELS_DIR = ROOT / ".models"       # downloaded model files (not committed)
COLLECTION = "docs"

# Retrieval. Default picked BY THE NUMBERS (eval/RESULTS.md, 15 Dec): dense beat hybrid and rerank on hit@1 and MRR for
# customer-worded questions; BM25 pulled hybrid down, and the reranker added ~1.5 s per question without a gain.
TOP_K = 5
DEFAULT_METHOD = "dense"
