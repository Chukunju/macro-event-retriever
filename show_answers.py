from src import config
from src.retrieval.embedder import SentenceEmbedder
from src.retrieval.index import get_collection
from src.retrieval.retriever import retrieve
from src.generation.answer_v2 import ask_verified

col, emb = get_collection(config.CHROMA_DIR), SentenceEmbedder()
for q in ["What happened when the Fed held rates steady at a meeting?",
          "What happened when the Fed hiked rates by 100 basis points?"]:
    res = retrieve(q, col, emb, k=5)
    out = ask_verified(q, res)
    print("\n#####", q)
    print("verified:", out["verified"], "| retrieved:", out["retrieved_events"])
    print("SUMMARY:", out["summary"])
    print("LIMITATIONS:", out["limitations"])
