"""Multi-turn chat with memory (needs internet + GEMINI_API_KEY).
python run_chat.py [--model NAME] [--thread NAME]     Type exit to quit.
Memory persists in memory/agent_memory.sqlite, per thread name."""
import sys

from src import config
from src.generation.agent_gemini import gemini_step
from src.generation.agent_graph import GraphAgent, sqlite_checkpointer
from src.generation.tools import EventTools
from src.retrieval.embedder import SentenceEmbedder
from src.retrieval.index import get_collection


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


if "--trace" in sys.argv:
    from src.observability.tracing import DEFAULT_PATH, setup_tracing
    setup_tracing()
    print(f"Tracing to {DEFAULT_PATH}")
thread = arg("--thread", "default")
agent = GraphAgent(gemini_step(arg("--model")),
                   EventTools(get_collection(config.CHROMA_DIR), SentenceEmbedder()), sqlite_checkpointer())
print(f"Thread: {thread}. Ask about CPI releases and Fed rate changes. Type exit to quit.")
while True:
    try:
        q = input("\nYou: ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if q.lower() in ("", "exit", "quit"):
        break
    out = agent.ask(q, thread)
    print("\nTOOL CALLS:", [c["name"] for c in out["tool_calls"]])
    print("\n" + out["summary"])
    print("LIMITATIONS:", out["limitations"])
    print("VERIFIED" if out["verified"] else "NOT VERIFIED: " + str(out["errors"]), f"| attempts {out['attempts']}")