"""Live check (needs internet + GEMINI_API_KEY): python run_ask_verified.py "your question" """
import json, sys
from src import config
from src.retrieval.embedder import SentenceEmbedder
from src.retrieval.index import get_collection
from src.retrieval.retriever import retrieve
from src.generation.answer_v2 import ask_verified

q = " ".join(sys.argv[1:]) or "CPI came in hot while the Fed was hiking"
res = retrieve(q, get_collection(config.CHROMA_DIR), SentenceEmbedder(), k=5)
out = ask_verified(q, res)
print(json.dumps(out, indent=2))
print("\nVERIFIED" if out["verified"] else "\nNOT VERIFIED:", out["errors"] if not out["verified"] else "")