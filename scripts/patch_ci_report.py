import pathlib

p = pathlib.Path("run_eval_ranking.py")
t = p.read_text(encoding="utf-8")
if "def paired_summary" in t:
    raise SystemExit("already patched")

helper = '''def paired_summary(base, other, seed=0, n_boot=2000):
    """Mean per-query difference (other - base) with a 95% bootstrap interval and a leave-one-out range."""
    d = np.array(other, dtype=float) - np.array(base, dtype=float)
    rng = np.random.default_rng(seed)
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    loo = [np.delete(d, i).mean() for i in range(len(d))] if len(d) > 1 else [d.mean()]
    wins, losses = int((d > 1e-9).sum()), int((d < -1e-9).sum())
    return float(d.mean()), float(lo), float(hi), wins, len(d) - wins - losses, losses, float(min(loo)), float(max(loo))


def report('''
old_def = "def report("
if t.count(old_def) != 1:
    raise SystemExit("NOT FOUND: def report - paste me run_eval_ranking.py")
t = t.replace(old_def, helper, 1)

anchor = "    names = list(rows)\n"
if t.count(anchor) != 1:
    raise SystemExit("NOT FOUND: names = list(rows) - paste me run_eval_ranking.py")
block = '''    base_name = "Dense (MiniLM)"
    if base_name in rows and len(rows) > 1 and len(per_query) > 1:
        out += ["", "Difference in nDCG@10 against dense (paired over queries; 95% bootstrap interval; the last "
                "column is the mean when each single query is left out in turn):\\n",
                "| System | Mean difference | 95% interval | Wins / ties / losses | Leave-one-out range |",
                "|---|---|---|---|---|"]
        for name in rows:
            if name == base_name:
                continue
            m, lo, hi, w, ti, lo_n, l_min, l_max = paired_summary(
                [x["ndcg10"] for x in rows[base_name]], [x["ndcg10"] for x in rows[name]])
            out.append(f"| {name} | {m:+.2f} | {lo:+.2f} to {hi:+.2f} | {w} / {ti} / {lo_n} | "
                       f"{l_min:+.2f} to {l_max:+.2f} |")
'''
t = t.replace(anchor, block + anchor, 1)
p.write_text(t, encoding="utf-8")
print("run_eval_ranking.py patched")
