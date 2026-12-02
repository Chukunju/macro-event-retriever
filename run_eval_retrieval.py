import random
import sys

import numpy as np

from eval.cases import FILTER_CASES, PARSER_CASES, PARSER_HOLDOUT, SEMANTIC_CASES
from src import config
from src.retrieval.query_parser import parse_query
from src.retrieval.retriever import retrieve

DEFAULTS = dict(event_type=None, surprise_label=None, fed_regime=None, direction=None,
                target_bp=None, target_yoy=None, target_mom=None, recent=False)
K = 5


def eval_parser(out):
    out.append("## 1. Query parser accuracy\n")
    for title, cases in (("Development set (used while building the parser)", PARSER_CASES),
                         ("Held-out set (never used to tune the parser)", PARSER_HOLDOUT)):
        passed, field_hits, failures = 0, {k: 0 for k in DEFAULTS}, []
        for text, exp in cases:
            want = {**DEFAULTS, **exp}
            got = parse_query(text)
            diffs = {k: (want[k], getattr(got, k)) for k in DEFAULTS if want[k] != getattr(got, k)}
            for k in DEFAULTS:
                field_hits[k] += k not in diffs
            if diffs:
                failures.append((text, diffs))
            else:
                passed += 1
        n = len(cases)
        out.append(f"**{title}:** whole-query accuracy **{passed}/{n}** ({100 * passed / n:.0f}%)\n")
        out.append("Per field: " + ", ".join(f"{k} {100 * v / n:.0f}%" for k, v in field_hits.items()) + "\n")
        if failures:
            out.append("Misparsed (expected -> got):\n")
            for text, diffs in failures:
                out.append(f"- \"{text}\": " + "; ".join(f"{k}: {w} -> {g}" for k, (w, g) in diffs.items()))
            out.append("")


def load_all(col):
    got = col.get(include=["metadatas", "embeddings"])
    return got["ids"], got["metadatas"], np.asarray(got["embeddings"], dtype=np.float32)


def top_k_semantic(emb, E, query, k):
    q = np.asarray(emb.encode([query])[0], dtype=np.float32)
    return list(np.argsort(-(E @ q))[:k])


def num_error(metas, accessor, target):
    vals = [accessor(m) for m in metas]
    vals = [abs(v - target) for v in vals if v is not None]
    return float(np.mean(vals)) if vals else float("nan")


def eval_filters(col, emb, out):
    ids, metas, E = load_all(col)
    index = {i: m for i, m in zip(ids, metas)}
    rng = random.Random(0)
    out.append("## 2. Retrieval: naive semantic search vs filters vs the full system\n")
    out.append("A = embeddings only, no filters (naive RAG). B = random events that satisfy the filters. "
               "C = this system. Precision@5 = share of the 5 results that satisfy the question's criteria "
               "(B and C satisfy the filters by construction, so the informative comparison is A against them, "
               "plus the numeric error). Numeric error = mean distance between the requested number and "
               "the results' value (lower is better).\n")
    out.append("| Question | Prec@5 A | Prec@5 B/C | Numeric error A | B | C |")
    out.append("|---|---|---|---|---|---|")
    sums = {"pa": [], "ea": [], "eb": [], "ec": []}
    for c in FILTER_CASES:
        pred = c["pred"]
        a_metas = [metas[i] for i in top_k_semantic(emb, E, c["query"], K)]
        pa = sum(map(pred, a_metas)) / K
        c_res = retrieve(c["query"], col, emb, k=K)
        c_metas = [index[p.event_id] for p in c_res.precedents]
        pc = sum(map(pred, c_metas)) / max(len(c_metas), 1)
        sums["pa"].append(pa)
        row = f"| {c['query']} | {pa:.2f} | {pc:.2f} |"
        if c.get("target"):
            acc, tgt, label = c["target"]
            pool = [m for m in metas if pred(m)]
            eb = float(np.mean([num_error(rng.sample(pool, min(K, len(pool))), acc, tgt) for _ in range(200)]))
            ea, ec = num_error(a_metas, acc, tgt), num_error(c_metas, acc, tgt)
            sums["ea"].append(ea); sums["eb"].append(eb); sums["ec"].append(ec)
            row += f" {ea:.2f} | {eb:.2f} | {ec:.2f} ({label}) |"
        else:
            row += " - | - | - |"
        out.append(row)
    out.append(f"\nMean precision@5 of naive search (A): **{np.mean(sums['pa']):.2f}**. "
               f"Mean numeric error: A {np.nanmean(sums['ea']):.2f}, B {np.nanmean(sums['eb']):.2f}, "
               f"C {np.nanmean(sums['ec']):.2f}.\n")


def eval_semantic(col, emb, out):
    ids, metas, E = load_all(col)
    out.append("## 3. Can embeddings alone understand queries the parser cannot read?\n")
    out.append("Precision@10 of pure embedding search against the base rate (the share of all events that "
               "satisfy the criteria). Lift above 1.0 means the embeddings help; around 1.0 means no better than "
               "picking events at random.\n")
    out.append("| Query | Precision@10 | Base rate | Lift |")
    out.append("|---|---|---|---|")
    lifts = []
    for c in SEMANTIC_CASES:
        pred = c["pred"]
        base = sum(map(pred, metas)) / len(metas)
        prec = sum(pred(metas[i]) for i in top_k_semantic(emb, E, c["query"], 10)) / 10
        lift = prec / base if base else float("nan")
        lifts.append(lift)
        out.append(f"| {c['query']} | {prec:.2f} | {base:.2f} | {lift:.1f}x |")
    out.append(f"\nMean lift: **{np.nanmean(lifts):.1f}x**.\n")


def main(col, emb):
    out = ["# Retrieval evaluation\n"]
    eval_parser(out)
    eval_filters(col, emb, out)
    eval_semantic(col, emb, out)
    text = "\n".join(out)
    print(text)
    (config.ROOT / "eval").mkdir(exist_ok=True)
    (config.ROOT / "eval" / "results_retrieval.md").write_text(text, encoding="utf-8")
    print("\nSaved to eval/results_retrieval.md")


if __name__ == "__main__":
    from src.retrieval.embedder import SentenceEmbedder
    from src.retrieval.index import get_collection
    main(get_collection(config.CHROMA_DIR), SentenceEmbedder())
