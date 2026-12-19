"""Faithfulness eval for the tool-calling agent (one model, no fallback).
python run_eval_agent.py --model gemini-3.5-flash-lite [--heldout] [--tag NAME]   (resumable)"""
import json, sys, time
from collections import Counter

from src import config
from src.generation.agent import run_agent
from src.generation.agent_gemini import gemini_step
from src.generation.tools import EventTools
from src.retrieval.embedder import SentenceEmbedder
from src.retrieval.index import get_collection


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


MODEL = arg("--model", config.LLM_MODEL)
if "--heldout2" in sys.argv:
    from eval.heldout2 import HELDOUT2_QUESTIONS as QUESTIONS
    SUFFIX = "-heldout2"
elif "--heldout" in sys.argv:
    from eval.heldout import HELDOUT_QUESTIONS as QUESTIONS
    SUFFIX = "-heldout"
else:
    from eval.cases import FAITHFULNESS_QUESTIONS as QUESTIONS
    SUFFIX = ""
if arg("--tag"):
    SUFFIX += "-" + arg("--tag")
NAME = f"{MODEL}{SUFFIX}"
RUNS = config.ROOT / "eval" / f"agent_runs_{NAME}.jsonl"
REPORT = config.ROOT / "eval" / f"results_agent_{NAME}.md"


def latest():
    d = {}
    if RUNS.exists():
        for line in RUNS.read_text(encoding="utf-8").splitlines():
            r = json.loads(line); d[r["question"]] = r
    return d


def run():
    col, emb, step = get_collection(config.CHROMA_DIR), SentenceEmbedder(), gemini_step(MODEL)
    done = {q for q, r in latest().items() if "error" not in r}
    for q in QUESTIONS:
        if q in done:
            print(f"skip (done): {q}"); continue
        t = time.time()
        try:
            out = run_agent(q, step, EventTools(col, emb))
            f = out["first_attempt"] or {}
            rec = {"question": q, "verified": out["verified"], "attempts": out["attempts"],
                   "first_ok": not any(f.values()), "first": f,
                   "n_tool_calls": len(out["tool_calls"]),
                   "tools": [c["name"] for c in out["tool_calls"]],
                   "tool_errors": sum(c["error"] for c in out["tool_calls"]),
                   "n_claims": len(out["claims"]), "n_autocited": len(out.get("autocited", [])), "errors": out["errors"], "summary": out["summary"], "limitations": out["limitations"],
                   "seconds": round(time.time() - t, 1)}
            print(("VERIFIED" if rec["verified"] else "NOT VERIFIED"),
                  f"({rec['attempts']} attempt(s), {rec['n_tool_calls']} tool call(s)):", q)
        except Exception as e:
            rec = {"question": q, "error": f"{type(e).__name__}: {str(e)[:200]}"}
            print("ERROR (rerun to resume):", q, "\n  ", rec["error"])
        with open(RUNS, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        time.sleep(3)


def summarize():
    L = latest()
    recs = [L[q] for q in QUESTIONS if q in L and "error" not in L[q]]
    n = len(recs)
    if not n:
        print("no completed runs"); return
    first_ok = sum(r["first_ok"] for r in recs)
    final_ok = sum(r["verified"] for r in recs)
    by_check = Counter()
    for r in recs:
        for k, v in (r.get("first") or {}).items():
            by_check[k] += bool(v)
    cats = Counter(e.split(":")[0][:70] for r in recs if not r["verified"] for e in r["errors"])
    lines = [f"# Tool-calling agent faithfulness ({NAME})", "",
             f"{n} of {len(QUESTIONS)} questions completed. One model, no fallback. Every answer is checked against what the tools returned.", "",
             "| Measure | Result |", "|---|---|",
             f"| Passed on first attempt | {first_ok} of {n} |",
             f"| Passed after at most one retry | {final_ok} of {n} |",
             f"| Mean attempts | {sum(r['attempts'] for r in recs) / n:.2f} |",
             f"| Mean tool calls per question | {sum(r['n_tool_calls'] for r in recs) / n:.1f} |",
             f"| Tool calls that returned an error | {sum(r['tool_errors'] for r in recs)} |",
             f"| Claims made (total) | {sum(r['n_claims'] for r in recs)} |",
             "", "Questions where a check failed on the first attempt:", ""]
    lines += [f"- {k}: {by_check.get(k, 0)}" for k in ("schema", "claims", "base", "counts", "no_tool")]
    if cats:
        lines += ["", "Remaining failures:", ""] + [f"- {k} ({v})" for k, v in cats.items()]
    lines += ["", "| Question | Verified | Attempts | Tools called |", "|---|---|---|---|"]
    lines += [f"| {r['question']} | {'yes' if r['verified'] else 'NO'} | {r['attempts']} | {', '.join(r['tools'])} |" for r in recs]
    text = "\n".join(lines) + "\n"
    REPORT.write_text(text, encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    run()
    summarize()