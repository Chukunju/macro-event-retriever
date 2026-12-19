"""Live check (needs internet + GEMINI_API_KEY): python run_ask_agent.py [--model NAME] "your question" """
import sys

from src import config
from src.generation.agent import run_agent
from src.generation.agent_gemini import gemini_step
from src.generation.tools import EventTools
from src.retrieval.embedder import SentenceEmbedder
from src.retrieval.index import get_collection

MODEL = None
if "--model" in sys.argv:
    i = sys.argv.index("--model")
    MODEL = sys.argv[i + 1]
    del sys.argv[i:i + 2]

q = " ".join(sys.argv[1:]) or "How did markets react to hot CPI compared with cold CPI?"
tools = EventTools(get_collection(config.CHROMA_DIR), SentenceEmbedder())
out = run_agent(q, gemini_step(MODEL), tools)
print("\nTOOL CALLS:")
for c in out["tool_calls"]:
    print("  ", c["name"], c["args"], "(ERROR)" if c["error"] else "")
print("\nSUMMARY:", out["summary"])
print("LIMITATIONS:", out["limitations"])
print("FIRST ATTEMPT ERRORS:", out["first_attempt"])
print("\nVERIFIED" if out["verified"] else "\nNOT VERIFIED: " + str(out["errors"]), f"| attempts {out['attempts']}")

