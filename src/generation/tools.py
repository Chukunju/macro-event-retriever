"""Tool layer for LLM tool calling. The model chooses what to look up; every number returned is
computed here from the dataset, so the model never does statistics itself.
Statistics follow the same rule as the original pipeline (context.stats_for): over ALL events matching the
filters, unless the question asks for the latest events or a numeric target, then over the shown events only.
Each result says which in stats_scope."""
import re
import os
from statistics import median

from pydantic import BaseModel, Field, ValidationError

from src.generation.claims import load_meta, metric_key
from src.generation.context import describe_filters, describe_targets

METRICS = ("SPY", "US10Y", "DXY", "GOLD")
WINDOWS = ("d0", "d5", "d20")


class SearchEventsArgs(BaseModel):
    query: str = Field(min_length=3, max_length=300,
                       description="Plain-language description of the situation, e.g. 'CPI came in hot while the Fed was hiking'")
    k: int = Field(default=5, ge=1, le=10, description="How many example events to return")


class ReactionStatsArgs(BaseModel):
    event_ids: list[str] = Field(min_length=1, max_length=50,
                                 description="Event ids exactly as returned by search_events, e.g. CPI-2022-06-10")


class CompareArgs(BaseModel):
    situation_a: str = Field(min_length=3, max_length=300, description="First situation, in plain language")
    situation_b: str = Field(min_length=3, max_length=300, description="Second situation, in plain language")
    k: int = Field(default=5, ge=3, le=10, description="Example events shown per situation")


TOOL_MODELS = {"search_events": SearchEventsArgs, "get_reaction_stats": ReactionStatsArgs,
               "compare_situations": CompareArgs}
TOOL_DESCRIPTIONS = {
    "search_events": "Find historical CPI releases and Fed rate changes that match a situation. Returns the total number of matching events, a few example records, and reaction statistics (stats_scope says whether they cover all matching events or only the examples). If the query names a year or a range of years, the statistics cover only matching events from those years (stats_scope says so and n_matching_in_years gives their count); n_matching_events is always the total across all years.",
    "get_reaction_stats": "Compute median, range and up-count of market reactions (SPY, US10Y, DXY, GOLD; day 0, 5 and 20 trading days) for specific event ids.",
    "compare_situations": "Search two situations and return reaction statistics for each plus the difference of medians (a minus b). stats_scope says whether each side's statistics cover all matching events or only the examples.",
}


def tool_specs():
    return [{"name": n, "description": TOOL_DESCRIPTIONS[n], "parameters": m.model_json_schema()}
            for n, m in TOOL_MODELS.items()]


def _stats(metas):
    out = {}
    for metric in METRICS:
        nd = 1 if metric == "US10Y" else 2
        for w in WINDOWS:
            key = metric_key(metric, w)
            vals = [m[key] for m in metas if m.get(key) is not None]
            if vals:
                out[f"{metric}_{w}"] = {"n": len(vals), "median": round(median(vals), nd),
                                        "min": round(min(vals), nd), "max": round(max(vals), nd),
                                        "up": sum(v > 0 for v in vals),
                                        "unit": "bp" if metric == "US10Y" else "pct"}
    return out


_R1 = re.compile(r"\b(?:between|from)\s+((?:19|20)\d{2})\s+(?:and|to|through)\s+((?:19|20)\d{2})\b", re.I)
_R2 = re.compile(r"\b((?:19|20)\d{2})\s*(?:-|\u2013|to|through)\s*((?:19|20)\d{2})\b", re.I)
_Y = re.compile(r"\b((?:19|20)\d{2})\b")


def _years(query):
    """Years named in the query: a single year, a list, or a range ("between 2004 and 2006", "2004-2006")."""
    q = query or ""
    m = _R1.search(q) or _R2.search(q)
    if m:
        lo, hi = sorted((int(m.group(1)), int(m.group(2))))
        return list(range(lo, hi + 1))
    return sorted({int(y) for y in _Y.findall(q)})


def _scope(res, query=""):
    """Mirror of context.stats_for: (covers_all_matches, metadata list the statistics are computed over)."""
    all_m = list(getattr(res, "all_matches", None) or [])
    p = res.parsed
    use_all = len(all_m) > len(res.precedents) and not getattr(p, "recent", False) and not describe_targets(p)
    if use_all:
        yrs = _years(query)
        if yrs:
            return "all_matching_in_years", [m for m in all_m if m.get("year") in yrs], yrs
        return "all_matching", all_m, []
    return "shown_only", [x.metadata for x in res.precedents], []


_RERANKER = None


def _env_reranker():
    """A shared cross-encoder when AGENT_RERANK=1, otherwise None (the default)."""
    global _RERANKER
    if os.environ.get("AGENT_RERANK") != "1":
        return None
    if _RERANKER is None:
        from src.retrieval.rerank import CrossEncoderReranker
        _RERANKER = CrossEncoderReranker()
    return _RERANKER


class EventTools:
    def __init__(self, collection=None, embedder=None, retrieve_fn=None, meta_loader=None, reranker=None):
        self.collection, self.embedder = collection, embedder
        self.reranker = reranker if reranker is not None else _env_reranker()
        self._retrieve, self._load = retrieve_fn, meta_loader
        self.seen = {}  # event_id -> metadata, for every event the model has been shown

    def _search(self, query, k):
        if self._retrieve is None:
            from src.retrieval.retriever import retrieve
            self._retrieve = retrieve
        self._last_query = query
        kw = {"reranker": self.reranker} if self.reranker is not None else {}
        res = self._retrieve(query, self.collection, self.embedder, k=k, **kw)
        for p in res.precedents:
            self.seen[p.event_id] = p.metadata
        return res

    def search_events(self, a: SearchEventsArgs):
        res = self._search(a.query, a.k)
        scope, metas, yrs = _scope(res, self._last_query)
        return {"n_matching_events": res.exact_matches, "n_shown": len(res.precedents),
                "filters": describe_filters(res.parsed), "preferred_values": describe_targets(res.parsed),
                "relaxed": bool(res.relaxed),
                "events": [{"event_id": p.event_id, "record": p.context_text} for p in res.precedents],
                "stats_scope": scope, "requested_years": yrs, "n_matching_in_years": (len(metas) if scope == "all_matching_in_years" else None),
                "stats_cover_n": len(metas), "stats": _stats(metas)}

    def get_reaction_stats(self, a: ReactionStatsArgs):
        ids = list(dict.fromkeys(a.event_ids))
        need = [i for i in ids if i not in self.seen]
        if need:
            loaded = (self._load or load_meta)(need)
            for i in need:
                if loaded.get(i):
                    self.seen[i] = loaded[i]
        found = [i for i in ids if i in self.seen]
        return {"event_ids": found, "missing": [i for i in ids if i not in self.seen],
                "stats_scope": "listed_ids", "stats_cover_n": len(found),
                "stats": _stats([self.seen[i] for i in found])}

    def _side(self, query, k):
        res = self._search(query, k)
        scope, metas, yrs = _scope(res, self._last_query)
        return {"situation": query, "n_matching_events": res.exact_matches,
                "filters": describe_filters(res.parsed),
                "event_ids": [p.event_id for p in res.precedents],
                "stats_scope": scope, "requested_years": yrs, "n_matching_in_years": (len(metas) if scope == "all_matching_in_years" else None),
                "stats_cover_n": len(metas), "stats": _stats(metas)}

    def compare_situations(self, a: CompareArgs):
        sa, sb = self._side(a.situation_a, a.k), self._side(a.situation_b, a.k)
        diff = {}
        for key, x in sa["stats"].items():
            y = sb["stats"].get(key)
            if y:
                diff[key] = {"median_a_minus_b": round(x["median"] - y["median"], 1 if key.startswith("US10Y") else 2),
                             "unit": x["unit"]}
        return {"a": sa, "b": sb, "median_difference": diff}

    def preload(self, ids):
        """Load metadata for event ids shown in earlier turns, so claims about them can still be verified."""
        need = [i for i in dict.fromkeys(ids) if i not in self.seen]
        if need:
            loaded = (self._load or load_meta)(need)
            for i in need:
                if loaded.get(i):
                    self.seen[i] = loaded[i]

    def call(self, name, args):
        model = TOOL_MODELS.get(name)
        if model is None:
            return {"error": f"unknown tool: {name}"}
        try:
            parsed = model.model_validate(args or {})
        except ValidationError as e:
            return {"error": "invalid arguments: " + str(e)[:300]}
        try:
            return getattr(self, name)(parsed)
        except Exception as e:
            return {"error": f"{type(e).__name__}: {str(e)[:200]}"}