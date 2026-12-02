import numpy as np

ASSET_LINES = [("SPY", "pct", "S&P 500 (SPY)"), ("US10Y", "bp", "10-year Treasury yield")]
HORIZONS = [(0, "day 0"), (5, "5 trading days"), (20, "20 trading days")]


def _fmt(v, kind):
    return f"{v:+.2f}%" if kind == "pct" else f"{v:+.1f} bp"


def stats_block(precedents) -> str:
    lines = []
    for asset, kind, name in ASSET_LINES:
        for k, label in HORIZONS:
            key = f"{asset}_d{k}_{kind}"
            vals = [p.metadata[key] for p in precedents if key in p.metadata]
            if not vals:
                continue
            up = sum(v > 0 for v in vals)
            lines.append(
                f"- {name}, {label}: median {_fmt(float(np.median(vals)), kind)}, "
                f"range {_fmt(min(vals), kind)} to {_fmt(max(vals), kind)}; "
                f"up in {up} of {len(vals)} events")
    if not lines:
        return ""
    return (f"Statistics over these {len(precedents)} retrieved events only "
            f"(computed by code, not all history):\n" + "\n".join(lines))


def describe_filters(p) -> str:
    bits = []
    if p.event_type:
        bits.append(f"event type {p.event_type}")
    if p.surprise_label:
        bits.append(f"CPI surprise {p.surprise_label}")
    if p.fed_regime:
        bits.append(f"Fed regime {p.fed_regime}")
    if p.direction:
        bits.append(f"Fed move {p.direction}")
    return ", ".join(bits) or "none recognised"


def describe_targets(p) -> str:
    bits = []
    if p.target_bp is not None:
        bits.append(f"size about {p.target_bp:.0f} bp")
    if p.target_yoy is not None:
        bits.append(f"annual inflation about {p.target_yoy:g}%")
    if p.target_mom is not None:
        bits.append(f"monthly CPI about {p.target_mom:g}%")
    return ", ".join(bits)


def retrieval_notes(result) -> list:
    n = len(result.precedents)
    if n == 0:
        return ["No matching events were found."]
    targets = describe_targets(result.parsed)
    interpreted = f"Question interpreted as: filters = {describe_filters(result.parsed)}"
    if targets:
        interpreted += f"; preferred values = {targets}"
    notes = [
        interpreted + ".",
        f"{result.exact_matches} event(s) in the database satisfy the filters; {n} shown.",
    ]
    if targets:
        notes.append("The preferred values are used only to rank events, not to filter them, so a shown event "
                     "can differ from the requested value; rely on each record's own figures.")
    if result.relaxed:
        notes.append("Some filters were relaxed because too few events satisfied all of them "
                     f"(dropped: {', '.join(result.relaxed)}).")
    if result.parsed.recent:
        notes.append("Events are the most recent matches, newest first.")
    else:
        notes.append("Events are ordered from closest to least close match.")
    return notes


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
            f"{len(result.precedents)} events shown above are examples from this set):\n" + "\n".join(lines))
