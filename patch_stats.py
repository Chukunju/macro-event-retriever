import pathlib


def edit(path, pairs):
    p = pathlib.Path(path)
    t = p.read_text(encoding="utf-8")
    for old, new in pairs:
        if t.count(old) != 1:
            raise SystemExit(f"NOT FOUND in {path}: {old[:60]!r} - paste me the file")
        t = t.replace(old, new)
    p.write_text(t, encoding="utf-8")
    print(path, "patched")


if "all_matches" in pathlib.Path("src/retrieval/retriever.py").read_text(encoding="utf-8"):
    raise SystemExit("already patched")

edit("src/retrieval/retriever.py", [
    ("    precedents: list = field(default_factory=list)\n",
     "    precedents: list = field(default_factory=list)\n    all_matches: list = field(default_factory=list)\n"),
    ('        got = _fetch(collection, where, ["metadatas"])\n',
     '        got = _fetch(collection, where, ["metadatas"])\n        result.all_matches = got["metadatas"]\n'),
    ('    got = _fetch(collection, where, ["metadatas", "embeddings"])\n',
     '    got = _fetch(collection, where, ["metadatas", "embeddings"])\n    result.all_matches = got["metadatas"]\n'),
])

edit("src/generation/prompt.py", [
    ("from src.generation.context import retrieval_notes, stats_block",
     "from src.generation.context import retrieval_notes, stats_for"),
    ("    stats = stats_block(result.precedents)\n", "    stats = stats_for(result)\n"),
    ("so the reader can tell whether that case was typical.",
     "so the reader can tell whether that case was typical. If the statistics block covers more events than "
     "the records shown, say that the statistics cover all N matching events and that the records are examples."),
])

with open("src/generation/context.py", "a", encoding="utf-8") as f:
    f.write('''

def _stats_lines(metas) -> list:
    lines = []
    for asset, kind, name in ASSET_LINES:
        for k, label in HORIZONS:
            key = f"{asset}_d{k}_{kind}"
            vals = [m[key] for m in metas if key in m]
            if not vals:
                continue
            up = sum(v > 0 for v in vals)
            lines.append(
                f"- {name}, {label}: median {_fmt(float(np.median(vals)), kind)}, "
                f"range {_fmt(min(vals), kind)} to {_fmt(max(vals), kind)}; "
                f"up in {up} of {len(vals)} events")
    return lines


def stats_for(result) -> str:
    p = result.parsed
    n_all = len(result.all_matches)
    use_all = n_all > len(result.precedents) and not p.recent and not describe_targets(p)
    if not use_all:
        return stats_block(result.precedents)
    lines = _stats_lines(result.all_matches)
    if not lines:
        return ""
    what = "the relaxed filters" if result.relaxed else "the filters"
    return (f"Statistics over all {n_all} events satisfying {what} (computed by code; the "
            f"{len(result.precedents)} events shown above are examples from this set):\\n" + "\\n".join(lines))
''')
print("src/generation/context.py patched")

with open("tests/test_generation.py", "a", encoding="utf-8") as f:
    f.write('''

from src.generation.context import stats_for


def test_stats_cover_all_matches_when_no_numeric_targets():
    r = _result()
    r.all_matches = [{"SPY_d0_pct": v} for v in (-3.0, -1.0, 1.0, 2.0, 4.0, 6.0)]
    s = stats_for(r)
    assert "all 6 events satisfying the filters" in s and "median +1.50%" in s


def test_stats_stay_on_shown_events_for_recent_or_targets():
    r = _result(recent=True)
    r.all_matches = [{"SPY_d0_pct": v} for v in (-3.0, 1.0, 2.0, 4.0)]
    assert "retrieved events only" in stats_for(r)
    r2 = _result()
    r2.parsed.target_bp = 75.0
    r2.all_matches = r.all_matches
    assert "retrieved events only" in stats_for(r2)
''')
print("tests/test_generation.py patched")
