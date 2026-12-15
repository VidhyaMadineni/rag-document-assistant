"""Project paths and settings in one place."""
from pathlib import Path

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
COLLECTION = "docs"

# Retrieval
TOP_K = 5
