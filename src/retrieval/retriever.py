import math
from dataclasses import dataclass, field

import numpy as np

from src.retrieval.query_parser import ParsedQuery, parse_query

RELAX_ORDER = ["fed_regime", "surprise_label"]
SCALES = {"yoy": 1.0, "bp": 25.0, "mom": 0.2}


@dataclass
class Precedent:
    event_id: str
    score: float | None
    semantic: float | None
    context_text: str
    metadata: dict


@dataclass
class RetrievalResult:
    parsed: ParsedQuery
    exact_matches: int
    relaxed: list = field(default_factory=list)
    precedents: list = field(default_factory=list)
    all_matches: list = field(default_factory=list)


def _where(parsed: ParsedQuery, dropped: list):
    conds = []
    if parsed.event_type:
        conds.append({"event_type": parsed.event_type})
    if parsed.surprise_label and "surprise_label" not in dropped:
        conds.append({"surprise_label": parsed.surprise_label})
    if parsed.fed_regime and "fed_regime" not in dropped:
        conds.append({"fed_regime": parsed.fed_regime})
    if parsed.direction:
        conds.append({"direction": parsed.direction})
    if not conds:
        return None
    return conds[0] if len(conds) == 1 else {"$and": conds}


def _closeness(value, target, scale):
    if value is None:
        return 0.0
    return math.exp(-abs(value - target) / scale)


def _numeric_score(parsed: ParsedQuery, meta: dict):
    parts = []
    if parsed.target_yoy is not None:
        v = meta.get("cpi_yoy_pct", meta.get("latest_cpi_yoy_pct"))
        parts.append(_closeness(v, parsed.target_yoy, SCALES["yoy"]))
    if parsed.target_mom is not None:
        parts.append(_closeness(meta.get("cpi_mom_pct"), parsed.target_mom, SCALES["mom"]))
    if parsed.target_bp is not None:
        v = meta.get("change_bp")
        parts.append(_closeness(abs(v) if v is not None else None, parsed.target_bp, SCALES["bp"]))
    return sum(parts) / len(parts) if parts else None


def _fetch(collection, where, include):
    if where:
        return collection.get(where=where, include=include)
    return collection.get(include=include)


def _has_numeric_target(parsed) -> bool:
    return any(getattr(parsed, a, None) is not None for a in ("target_yoy", "target_mom", "target_bp"))


def retrieve(query: str, collection, embedder, k: int = 5, reranker=None, pool: int = 30) -> RetrievalResult:
    parsed = parse_query(query)

    steps, dropped = [[]], []
    for name in RELAX_ORDER:
        if getattr(parsed, name):
            dropped = dropped + [name]
            steps.append(list(dropped))

    exact = None
    chosen, ids = [], []
    for drop in steps:
        ids = _fetch(collection, _where(parsed, drop), [])["ids"]
        if exact is None:
            exact = len(ids)
        chosen = drop
        if len(ids) >= k:
            break

    result = RetrievalResult(parsed=parsed, exact_matches=exact, relaxed=chosen)
    if not ids:
        return result
    where = _where(parsed, chosen)

    if parsed.recent:
        got = _fetch(collection, where, ["metadatas"])
        result.all_matches = got["metadatas"]
        rows = sorted(zip(got["ids"], got["metadatas"]), key=lambda x: x[1]["event_date"], reverse=True)[:k]
        for eid, meta in rows:
            result.precedents.append(Precedent(eid, None, None, meta["context_text"], meta))
        return result

    got = _fetch(collection, where, ["metadatas", "embeddings"])
    result.all_matches = got["metadatas"]
    qvec = np.asarray(embedder.encode([query])[0], dtype=np.float32)
    sims = np.asarray(got["embeddings"], dtype=np.float32) @ qvec

    scored = []
    for eid, meta, sem in zip(got["ids"], got["metadatas"], sims):
        sem = float(sem)
        num = _numeric_score(parsed, meta)
        score = sem if num is None else 0.5 * sem + 0.5 * num
        scored.append(Precedent(eid, round(score, 4), round(sem, 4), meta["context_text"], meta))
    scored.sort(key=lambda p: (-p.score, p.event_id))
    if reranker is not None and not _has_numeric_target(parsed) and len(scored) > 1:
        size = max(pool, k)
        head, tail = scored[:size], scored[size:]
        ce = reranker.score(query, [p.context_text for p in head])
        head = [p for _, p in sorted(zip(ce, head), key=lambda x: (-x[0], x[1].event_id))]
        scored = head + tail
    result.precedents = scored[:k]
    return result
