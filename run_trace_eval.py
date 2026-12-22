"""Run the 12 original questions through the traced LangGraph agent (needs internet).
python run_trace_eval.py [--model NAME]; then: python scripts/summarize_traces.py traces/eval_spans.jsonl"""
import sys
import time

from langgraph.checkpoint.memory import InMemorySaver

from eval.cases import FAITHFULNESS_QUESTIONS
from src import config
from src.generation.agent_gemini import gemini_step
from src.generation.agent_graph import GraphAgent
from src.generation.tools import EventTools
from src.observability.tracing import setup_tracing
from src.retrieval.embedder import SentenceEmbedder
from src.retrieval.index import get_collection

model = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else None
setup_tracing(path="traces/eval_spans.jsonl")
col, emb, step = get_collection(config.CHROMA_DIR), SentenceEmbedder(), gemini_step(model)
ok = first = 0
for i, q in enumerate(FAITHFULNESS_QUESTIONS, 1):
    agent = GraphAgent(step, EventTools(col, emb), InMemorySaver())
    try:
        out = agent.ask(q, thread_id=f"q{i}")
    except Exception as e:
        print("ERROR:", q, "\n  ", f"{type(e).__name__}: {str(e)[:150]}")
        continue
    ok += out["verified"]
    first += out["verified"] and out["attempts"] == 1
    print("VERIFIED" if out["verified"] else "NOT VERIFIED", f"({out['attempts']} attempt(s)):", q)
    time.sleep(3)
print(f"\n{ok} verified, {first} on the first attempt, of {len(FAITHFULNESS_QUESTIONS)}")