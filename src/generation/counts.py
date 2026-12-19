"""Consistency checks on counts and scope in an answer.
check_counts: any phrase stating how many events MATCH (or the total) must equal a total the retrieval step reported.
check_scope: tool statistics cover only the events shown, so "across all matching events" is wrong."""
import re

_W = r"(?:[A-Za-z-]+\s+){0,3}"
PATTERNS = [
    re.compile(r"\b(\d+)\s+" + _W + r"(?:matching|qualifying)\s+" + _W + r"(?:events|releases|reports|meetings|days)\b", re.I),
    re.compile(r"\b(?:out of|of)\s+(\d+)\s+(?:total|matching)\b", re.I),
    re.compile(r"\b(\d+)\s+" + _W + r"(?:events|releases|reports)\s+in\s+(?:total|the database)\b", re.I),
]
SCOPE = re.compile(r"\b(?:across|over|cover(?:s|ing)?|for)\s+all\s+(?:the\s+)?(?:\d+\s+)?(?:(?:matching|database)\s+)+events\b", re.I)


def check_counts(text, n_matching):
    """n_matching: an int, or a collection of valid totals. Empty or None skips the check."""
    if n_matching is None:
        return []
    valid = {n_matching} if isinstance(n_matching, int) else set(n_matching)
    if not valid:
        return []
    listed = ", ".join(str(v) for v in sorted(valid))
    errors, seen = [], set()
    for pat in PATTERNS:
        for m in pat.finditer(text or ""):
            n = int(m.group(1))
            if n not in valid and (n, m.group(0)) not in seen:
                seen.add((n, m.group(0)))
                errors.append(f'"{m.group(0)}" says {n}, but the retrieval results list {listed} matching events; '
                              f'call the events shown "retrieved events" instead')
    return errors


def check_scope(text):
    return [f'"{m.group(0)}": the tool statistics cover only the events shown (stats_cover_n), not all matching events'
            for m in SCOPE.finditer(text or "")]