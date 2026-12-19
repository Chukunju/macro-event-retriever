"""Count-consistency check: any phrase that states how many events MATCH (or the total) must equal
the number the retrieval step reported. Catches "statistics cover all 5 matching events" next to
"41 matching events in total"."""
import re

_W = r"(?:[A-Za-z-]+\s+){0,3}"
PATTERNS = [
    re.compile(r"\b(\d+)\s+" + _W + r"(?:matching|qualifying)\s+" + _W + r"(?:events|releases|reports|meetings|days)\b", re.I),
    re.compile(r"\b(?:out of|of)\s+(\d+)\s+(?:total|matching)\b", re.I),
    re.compile(r"\b(\d+)\s+" + _W + r"(?:events|releases|reports)\s+in\s+(?:total|the database)\b", re.I),
]


def check_counts(text, n_matching):
    """Return error strings; empty when consistent or when n_matching is unknown."""
    if n_matching is None:
        return []
    errors, seen = [], set()
    for pat in PATTERNS:
        for m in pat.finditer(text or ""):
            n = int(m.group(1))
            if n != n_matching and (n, m.group(0)) not in seen:
                seen.add((n, m.group(0)))
                errors.append(f'"{m.group(0)}" says {n}, but the retrieval notes list {n_matching} matching events; '
                              f'call the events shown "retrieved events" instead')
    return errors