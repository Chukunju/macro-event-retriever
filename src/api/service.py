import pandas as pd

from src import config
from src.features.reactions import KIND, PATH_DAYS, reaction_path
from src.generation.context import describe_filters, describe_targets
from src.generation.validated import answer_with_validation
from src.retrieval.retriever import retrieve

ROW_KEYS = ["event_id", "event_type", "event_date", "surprise_label", "fed_regime", "cpi_yoy_pct", "cpi_mom_pct",
            "surprise_pp", "direction", "change_bp", "fed_target", "latest_cpi_yoy_pct",
            "SPY_d0_pct", "SPY_d5_pct", "SPY_d20_pct", "US10Y_d0_bp", "US10Y_d5_bp", "US10Y_d20_bp",
            "DXY_d0_pct", "DXY_d5_pct", "DXY_d20_pct", "GOLD_d0_pct", "GOLD_d5_pct", "GOLD_d20_pct"]


def _row(meta: dict) -> dict:
    return {k: meta[k] for k in ROW_KEYS if k in meta}


def load_prices(path=None):
    path = path or (config.RAW_DIR / "market_prices.parquet")
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    return df.set_index("date").sort_index()


def build_paths(prices, dates_by_id: dict) -> dict:
    paths = {"days": PATH_DAYS}
    for asset, kind in KIND.items():
        if asset not in prices:
            continue
        series = prices[asset].dropna().sort_index()
        paths[asset] = {
            eid: [None if v is None or pd.isna(v) else round(float(v), 4) for v in reaction_path(series, d, kind)]
            for eid, d in dates_by_id.items()}
    return paths


def build_response(question: str, res, ans=None, answer_error=None, prices=None) -> dict:
    p = res.parsed
    out = {
        "question": question,
        "interpreted": {"filters": describe_filters(p), "targets": describe_targets(p), "recent": p.recent},
        "exact_matches": res.exact_matches,
        "relaxed": res.relaxed,
        "precedents": [{**_row(pr.metadata), "event_id": pr.event_id, "score": pr.score,
                        "context_text": pr.context_text} for pr in res.precedents],
        "matches": sorted((_row(m) for m in res.all_matches), key=lambda r: r.get("event_date", "")),
        "answer": None,
        "answer_error": answer_error,
        "paths": None,
    }
    if ans is not None:
        out["answer"] = {"summary": ans["summary"], "limitations": ans.get("limitations", ""),
                         "cited_events": ans["cited_events"], "validation": ans["validation"]}
    if prices is not None and out["matches"]:
        out["paths"] = build_paths(prices, {m["event_id"]: m["event_date"] for m in out["matches"]})
    return out


def ask(question: str, k, col, emb, llm=None, with_answer: bool = True, prices=None) -> dict:
    res = retrieve(question, col, emb, k=k)
    if not with_answer:
        return build_response(question, res, prices=prices)
    try:
        ans = answer_with_validation(question, res, llm=llm)
    except Exception as e:
        return build_response(question, res, answer_error=f"{type(e).__name__}: {str(e)[:300]}", prices=prices)
    return build_response(question, res, ans, prices=prices)
