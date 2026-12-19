"""Faithfulness eval for the claim-verified path.
python run_eval_claims.py [--model gemini-3.5-flash-lite]   (resumable; one results file per model)"""
import json, sys, time
from collections import Counter

from src import config
from eval.cases import FAITHFULNESS_QUESTIONS
from src.retrieval.embedder import SentenceEmbedder
from src.retrieval.index import get_collection
from src.retrieval.retriever import retrieve
from src.generation.answer_v2 import ask_verified

if "--model" in sys.argv:
    config.LLM_MODEL = sys.argv[sys.argv.index("--model") + 1]
MODEL = config.LLM_MODEL
if "--pin" in sys.argv:
    import src.generation.llm as _llm
    _llm.FALLBACK_MODELS = []
    MODEL = MODEL + "-pinned"
AUTOCITE = "--autocite" in sys.argv
if AUTOCITE:
    MODEL = MODEL + "-autocite"
if "--heldout" in sys.argv:
    from eval.heldout import HELDOUT_QUESTIONS as FAITHFULNESS_QUESTIONS
    MODEL = MODEL + "-heldout"
if "--tag" in sys.argv:
    MODEL = MODEL + "-" + sys.argv[sys.argv.index("--tag") + 1]
RUNS = config.ROOT / "eval" / f"claims_runs_{MODEL}.jsonl"
REPORT = config.ROOT / "eval" / f"results_claims_{MODEL}.md"


def latest():
    d = {}
    if RUNS.exists():
        for line in RUNS.read_text(encoding="utf-8").splitlines():
            r = json.loads(line); d[r["question"]] = r
    return d


def run():
    col, emb = get_collection(config.CHROMA_DIR), SentenceEmbedder()
    done = {q for q, r in latest().items() if "error" not in r}
    for q in FAITHFULNESS_QUESTIONS:
        if q in done:
            print(f"skip (done): {q}"); continue
        t = time.time()
        try:
            res = retrieve(q, col, emb, k=5)
            out = ask_verified(q, res, autocite=AUTOCITE)
            f = out.get("first_attempt") or {"schema": [], "claims": [], "base": []}
            rec = {"question": q, "verified": out["verified"], "attempts": out["attempts"],
                   "first_ok": not (f["schema"] or f["claims"] or f["base"] or f.get("counts")),
                   "first_schema": f["schema"], "first_claims": f["claims"], "first_base": f["base"], "first_counts": f.get("counts", []),
                   "n_claims": len(out["claims"]), "n_autocited": len(out.get("autocited", [])), "errors": out["errors"], "seconds": round(time.time() - t, 1)}
            print(("VERIFIED" if rec["verified"] else "NOT VERIFIED"), f"({rec['attempts']} attempt(s)):", q)
        except Exception as e:
            rec = {"question": q, "error": f"{type(e).__name__}: {str(e)[:200]}"}
            print("ERROR (rerun to resume):", q, "\n  ", rec["error"])
        with open(RUNS, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        time.sleep(3)


def summarize():
    L = latest()
    recs = [L[q] for q in FAITHFULNESS_QUESTIONS if q in L and "error" not in L[q]]
    n = len(recs)
    if not n:
        print("no completed runs"); return
    first_ok = sum(r["first_ok"] for r in recs)
    final_ok = sum(r["verified"] for r in recs)
    claim_err = sum(len(r["first_claims"]) for r in recs)
    count_err = sum(len(r.get("first_counts", [])) for r in recs)
    claims_only = sum(1 for r in recs if r["first_claims"] and not r["first_base"] and not r["first_schema"])
    cats = Counter(e.split(":")[0][:60] for r in recs if not r["verified"] for e in r["errors"])
    lines = [f"# Claim-verified faithfulness ({MODEL})", "",
             f"{n} questions completed of {len(FAITHFULNESS_QUESTIONS)}. Every number stated for a single event is a claim checked against the dataset, on top of the original validator.", "",
             "| Measure | Result |", "|---|---|",
             f"| Passed on first attempt | {first_ok} of {n} ({first_ok / n:.0%}) |",
             f"| Passed after at most one retry | {final_ok} of {n} ({final_ok / n:.0%}) |",
             f"| Mean attempts | {sum(r['attempts'] for r in recs) / n:.2f} |",
             f"| Answers where autocite added citations | {sum(1 for r in recs if r.get('n_autocited')) } of {n} |",
             f"| Claims made (total) | {sum(r['n_claims'] for r in recs)} |",
             f"| Wrong claims caught on first attempt | {claim_err} |",
             f"| Count contradictions caught on first attempt | {count_err} |",
             f"| Questions where only the claim check caught a problem on first attempt | {claims_only} |"]
    if cats:
        lines += ["", "Remaining failures:", ""] + [f"- {k} ({v})" for k, v in cats.items()]
    text = "\n".join(lines) + "\n"
    REPORT.write_text(text, encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    run()
    summarize()