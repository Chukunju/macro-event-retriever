import json
from src import config
from src.retrieval.embedder import SentenceEmbedder
from src.retrieval.index import build_index

docs = [json.loads(line) for line in open(config.PROCESSED_DIR / "documents.jsonl", encoding="utf-8")]
print(f"Loaded {len(docs)} documents. Loading embedding model (first run downloads ~90 MB)...")

embedder = SentenceEmbedder()
col = build_index(docs, embedder, config.CHROMA_DIR)
print(f"Indexed {col.count()} events in {config.CHROMA_DIR}")
