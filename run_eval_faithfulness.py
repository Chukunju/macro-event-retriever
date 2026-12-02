import json
import time
from collections import Counter

from eval.cases import FAITHFULNESS_QUESTIONS
from src import config
from src.generation.context import describe_filters, describe_targets
from src.generation.validated import answer_with_validation
from src.retrieval.retriever import retrieve

RUNS = config.ROOT / "eval" / "faithfulness_runs.jsonl"
REPORT = config.ROOT / "eval" / "results_faithfulness.md"


def categorize(err: str) -> str:
    e = err.lower()
    if "valid json" in e:
        return "invalid JSON"
    if "never retrieved" in e:
        return "cited an event that was not retrieved"
    if "no event citations" in e:
        return "no citations at all"
    if "no citation" in e:
        return "sentence with numbers but no citation"
    if "numbers in" in e:
        return "number not found in the source"
    return "other"


def latest_records(path):
    latest = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            latest[r["question"]] = r
    return latest


def run(col, emb, questions, llm=None, path=RUNS, pause=3.0, k=5):
    done = {q for q, r in latest_records(path).items() if "error" not in r}
    for q in questions:
        if q in done:
            print(f"skip (already done): {q}")
            continue
        t = time.time()
        try:
            res = retrieve(q, col, emb, k=k)
            ans = answer_with_validation(q, res, llm=llm)
            v = ans["validation"]
            rec = {"question": q, "filters": describe_filters(res.parsed), "targets": describe_targets(res.parsed),
                   "recent": res.parsed.recent, "exact_matches": res.exact_matches, "relaxed": res.relaxed,
                   "n_retrieved": len(res.precedents), "attempts": v["attempts"], "ok": v["ok"],
                   "first_attempt_errors": v.get("first_attempt_errors", []), "errors": v["errors"],
                   "warnings": v["warnings"], "seconds": round(time.time() - t, 1)}
            status = "VALIDATED" if v["ok"] else "NOT VERIFIED"
            print(f"{status} ({v['attempts']} attempt(s), {rec['seconds']}s): {q}")
        except Exception as e:
            rec = {"question": q, "error": f"{type(e).__name__}: {str(e)[:200]}"}
            print(f"ERROR (will retry on the next run): {q}\n   {rec['error']}")
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        time.sleep(pause)


def summarize(questions, path=RUNS):
    latest = latest_records(path)
    recs = [latest[q] for q in questions if q in latest and "error" not in latest[q]]
    errs = [latest[q] for q in questions if q in latest and "error" in latest[q]]
    missing = [q for q in questions if q not in latest]
    n = len(recs)
    out = ["# Answer faithfulness evaluation\n"]
    out.append(f"Questions completed: **{n}/{len(questions)}**"
               + (f" ({len(errs)} failed on infrastructure errors, {len(missing)} not run yet)" if len(errs) + len(missing) else "")
               + "\n")
    if n:
        first_ok = sum(1 for r in recs if r["ok"] and r["attempts"] <= 1)
        final_ok = sum(1 for r in recs if r["ok"])
        out.append(f"- Passed validation on the first attempt: **{first_ok}/{n}** ({100 * first_ok / n:.0f}%)")
        out.append(f"- Passed validation after at most one retry: **{final_ok}/{n}** ({100 * final_ok / n:.0f}%)")
        out.append(f"- Mean attempts per question: **{sum(r['attempts'] for r in recs) / n:.2f}**\n")
        cats = Counter(categorize(e) for r in recs for e in r["first_attempt_errors"])
        if cats:
            out.append("What went wrong on first attempts (count of problems):\n")
            for c, v in cats.most_common():
                out.append(f"- {c}: {v}")
            out.append("")
        out.append("| Question | Filters | Matching events | Attempts | Result |")
        out.append("|---|---|---|---|---|")
        for r in recs:
            res = "validated" if r["ok"] else "NOT VERIFIED"
            relaxed = f" (relaxed: {', '.join(r['relaxed'])})" if r["relaxed"] else ""
            out.append(f"| {r['question']} | {r['filters']}{relaxed} | {r['exact_matches']} | {r['attempts']} | {res} |")
        out.append("")
    if errs:
        out.append("Infrastructure errors (rerun the script to retry these):\n")
        for r in errs:
            out.append(f"- {r['question']}: {r['error']}")
        out.append("")
    out.append("What validation does and does not show: it checks that cited events were retrieved, that every "
               "sentence with numbers is cited, and that every number appears in the records, statistics or notes "
               "with the same sign. It does not check direction words, interpretation, or whether the retrieved "
               "events were the right ones.\n")
    text = "\n".join(out)
    REPORT.write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    from src.retrieval.embedder import SentenceEmbedder
    from src.retrieval.index import get_collection
    run(get_collection(config.CHROMA_DIR), SentenceEmbedder(), FAITHFULNESS_QUESTIONS)
    print("\n" + summarize(FAITHFULNESS_QUESTIONS))
    print("Saved to eval/results_faithfulness.md")
