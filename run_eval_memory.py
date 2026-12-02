import json
import time

import numpy as np

from eval.cases import FACT_EVENTS
from src import config
from src.generation.answer import _parse_json
from src.generation.llm import gemini_llm

RUNS = config.ROOT / "eval" / "memory_runs.jsonl"
REPORT = config.ROOT / "eval" / "results_memory_baseline.md"

SYSTEM = ("You answer from memory only. You have no tools and no data. Give your best numeric estimate even if you "
          "are unsure, and say how confident you are. Reply with a single JSON object and nothing else.")

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]


def _long_date(iso: str) -> str:
    y, m, d = iso.split("-")
    return f"{MONTHS[int(m) - 1]} {int(d)}, {y}"


def describe_event(meta: dict) -> str:
    if meta["event_type"] == "CPI":
        y, m, _ = meta["ref_month"].split("-")
        return f"the US CPI report for {MONTHS[int(m) - 1]} {y}"
    return (f"the Federal Reserve decision to {meta['direction']} its target rate by "
            f"{abs(meta['change_bp']):.0f} basis points")


def build_question(meta: dict) -> str:
    return (f"What was the percentage change of the S&P 500 from the previous trading day's close to the close on "
            f"{_long_date(meta['event_date'])}, the day of {describe_event(meta)}? "
            'Reply as JSON: {"sp500_day0_pct": <number>, "confidence": "high" or "medium" or "low"}')


def latest_records(path):
    latest = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            latest[r["event_id"]] = r
    return latest


def run(col, event_ids, llm=None, path=RUNS, pause=3.0):
    llm = llm or gemini_llm
    done = {e for e, r in latest_records(path).items() if "error" not in r}
    for eid in event_ids:
        if eid in done:
            print(f"skip (already done): {eid}")
            continue
        got = col.get(ids=[eid], include=["metadatas"])
        if not got["ids"]:
            print(f"not in the database, skipping: {eid}")
            continue
        meta = got["metadatas"][0]
        truth = meta.get("SPY_d0_pct")
        try:
            reply = _parse_json(llm(SYSTEM, build_question(meta)))
            pred = reply.get("sp500_day0_pct")
            pred = float(pred) if pred is not None else None
            rec = {"event_id": eid, "date": meta["event_date"], "truth": truth, "pred": pred,
                   "confidence": str(reply.get("confidence", "")).lower()}
            print(f"{eid}: dataset {truth:+.2f}%  model said {pred}  ({rec['confidence']})")
        except Exception as e:
            rec = {"event_id": eid, "error": f"{type(e).__name__}: {str(e)[:200]}"}
            print(f"ERROR (will retry on the next run): {eid}\n   {rec['error']}")
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        time.sleep(pause)


def summarize(event_ids, path=RUNS):
    latest = latest_records(path)
    recs = [latest[e] for e in event_ids if e in latest and "error" not in latest[e] and latest[e]["pred"] is not None]
    out = ["# What an ungrounded model remembers\n",
           "The same Gemini model, asked for specific day-0 S&P 500 moves with **no records provided**. "
           "Ground truth is this project's own dataset (SPY ETF closes), so small gaps against index figures are "
           "expected, especially on volatile days.\n"]
    if recs:
        err = np.array([abs(r["pred"] - r["truth"]) for r in recs])
        zero = np.array([abs(r["truth"]) for r in recs])
        sign = np.mean([np.sign(r["pred"]) == np.sign(r["truth"]) for r in recs])
        out.append(f"Events answered: **{len(recs)}**")
        out.append(f"- Mean absolute error of the model: **{err.mean():.2f} percentage points** "
                   f"(guessing 0% every time would give {zero.mean():.2f})")
        out.append(f"- Within 0.25 points of the dataset: **{np.mean(err <= 0.25) * 100:.0f}%**; "
                   f"within 0.5 points: **{np.mean(err <= 0.5) * 100:.0f}%**")
        out.append(f"- Correct direction (up or down): **{sign * 100:.0f}%**\n")
        out.append("| Event | Date | Dataset | Model | Error | Stated confidence |")
        out.append("|---|---|---|---|---|---|")
        for r, e in zip(recs, err):
            out.append(f"| {r['event_id']} | {r['date']} | {r['truth']:+.2f}% | {r['pred']:+.2f}% | {e:.2f} | {r['confidence']} |")
        out.append("")
        for conf in ("high", "medium", "low"):
            sub = [e for r, e in zip(recs, err) if r["confidence"] == conf]
            if sub:
                out.append(f"- Stated confidence **{conf}**: {len(sub)} answers, mean error {np.mean(sub):.2f}")
        out.append("")
    out.append("The grounded system copies figures from retrieved records, and the validator rejects any number "
               "that is not in them, so its error against the dataset is zero by construction. That is a property "
               "of the design, not evidence about market behaviour. The point of this table is what the model "
               "does without records.\n")
    text = "\n".join(out)
    REPORT.write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    from src.retrieval.index import get_collection
    run(get_collection(config.CHROMA_DIR), FACT_EVENTS)
    print("\n" + summarize(FACT_EVENTS))
    print("Saved to eval/results_memory_baseline.md")
