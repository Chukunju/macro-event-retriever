import pathlib
import sys

PAIRS = []


def add(old, new):
    PAIRS.append((old, new))


add("""def load_resources():
    from src.retrieval.embedder import SentenceEmbedder
    from src.retrieval.index import get_collection
    return get_collection(config.CHROMA_DIR), SentenceEmbedder()


def call_backend(question: str, k: int, with_answer: bool) -> dict:
    url = os.getenv("MACRO_API_URL")
    if url:
        import requests
        r = requests.post(f"{url.rstrip('/')}/ask",
                          json={"question": question, "k": k, "with_answer": with_answer}, timeout=900)
        r.raise_for_status()
        return r.json()
    from src.api import service
    col, emb = load_resources()
    return service.ask(question, k, col, emb, None, with_answer)
""", """def load_resources():
    from src.api.service import load_prices
    from src.retrieval.embedder import SentenceEmbedder
    from src.retrieval.index import get_collection
    return get_collection(config.CHROMA_DIR), SentenceEmbedder(), load_prices()


@st.cache_resource
def answer_cache() -> dict:
    return {}


def call_backend(question: str, k: int, with_answer: bool) -> dict:
    url = os.getenv("MACRO_API_URL")
    cache = answer_cache()
    key = (question, k, with_answer, bool(url))
    if key in cache:
        return {**cache[key], "from_cache": True}
    if url:
        import requests
        r = requests.post(f"{url.rstrip('/')}/ask",
                          json={"question": question, "k": k, "with_answer": with_answer}, timeout=900)
        r.raise_for_status()
        res = r.json()
    else:
        from src.api import service
        col, emb, prices = load_resources()
        res = service.ask(question, k, col, emb, None, with_answer, prices)
    ans = res.get("answer")
    if not res.get("answer_error") and (not with_answer or (ans and ans["validation"]["ok"])):
        cache[key] = res
    return res
""")

add("""def styled_table(df, pal):""", """def legend_html(pal):
    def chip(colour, text):
        return (f'<span style="display:inline-block;width:12px;height:12px;border-radius:3px;background:{colour};'
                f'margin-right:6px;vertical-align:middle"></span>{text}&nbsp;&nbsp;&nbsp;&nbsp;')
    return ('<span style="font-size:.85rem;color:#64748B">Colour key: '
            + chip(pal["neg"], "fell") + chip(pal["mid_chart"], "little change") + chip(pal["pos"], "rose")
            + "</span>")


def example_cards(precedents, col, kind, pal):
    cols = st.columns(len(precedents))
    for c, p in zip(cols, precedents):
        v = p.get(col)
        ok = v is not None and not pd.isna(v)
        c.markdown(kpi(p["event_id"], fmt(v, kind) if ok else "n/a", p.get("event_date", ""),
                       sign_color(v, pal) if ok else NEUTRAL), unsafe_allow_html=True)


def path_chart(r, prefix, title, ids, pal):
    paths = r.get("paths") or {}
    data = paths.get(prefix)
    if not data:
        return None
    rows = [{"event_id": e, "day": d, "value": v} for e, vals in data.items() if e in ids
            for d, v in zip(paths["days"], vals) if v is not None]
    df = pd.DataFrame(rows)
    if df.empty:
        return None
    final = df.sort_values("day").groupby("event_id")["value"].last().rename("final")
    df = df.join(final, on="event_id")
    lim = max(float(final.abs().quantile(0.95)), 1e-9)
    agg = df.groupby("day")["value"].agg(median="median", low=lambda s: s.quantile(0.25),
                                         high=lambda s: s.quantile(0.75), n="count").reset_index()
    x = alt.X("day:Q", title="Trading days from the event (0 = reaction day)")
    lines = alt.Chart(df).mark_line(opacity=0.28, strokeWidth=1).encode(
        x=x, y=alt.Y("value:Q", title=title), detail="event_id:N",
        color=alt.Color("final:Q", legend=None, scale=alt.Scale(
            domain=[-lim, 0, lim], range=[pal["neg"], pal["mid_chart"], pal["pos"]], clamp=True)))
    band = alt.Chart(agg).mark_area(opacity=0.18, color=NEUTRAL).encode(x="day:Q", y="low:Q", y2="high:Q")
    median = alt.Chart(agg).mark_line(color="#0F172A", strokeWidth=3).encode(
        x="day:Q", y="median:Q",
        tooltip=[alt.Tooltip("day:Q", title="Day"), alt.Tooltip("median:Q", title="Median", format="+.2f"),
                 alt.Tooltip("low:Q", title="25th percentile", format="+.2f"),
                 alt.Tooltip("high:Q", title="75th percentile", format="+.2f"),
                 alt.Tooltip("n:Q", title="Events")])
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(strokeDash=[4, 4], color=NEUTRAL).encode(y="y:Q")
    start = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(strokeDash=[2, 2], color=NEUTRAL).encode(x="x:Q")
    return alt.layer(band, lines, median, zero, start).properties(height=340)


def styled_table(df, pal):""")

add("""    elif r["matches"]:
        st.info("No events in the selected years have data for this market and time window.")
""", """        st.markdown(legend_html(pal), unsafe_allow_html=True)
    elif r["matches"]:
        st.info("No events in the selected years have data for this market and time window.")
    if r.get("from_cache"):
        st.caption("Loaded from this session's cache, so no new AI call was made.")
""")

add("""        st.subheader(f"Example events ({len(r['precedents'])})")
        for p in r["precedents"]:""", """        st.subheader(f"Example events ({len(r['precedents'])})")
        if r["precedents"]:
            example_cards(r["precedents"], col, kind, pal)
        for p in r["precedents"]:""")

add("""        if len(d):
            st.caption("Each dot is one event.""", """        if len(d):
            pc = path_chart(r, prefix, f"{asset}: cumulative move since the close before the event "
                                       f"({'%' if kind == 'pct' else 'bp'})", set(d["event_id"]), pal)
            if pc is not None:
                st.markdown("**What typically happened around the event**")
                st.caption("Thin lines are individual events, coloured by where they ended. The thick line is the "
                           "median, and the shaded band covers the middle half of events. Day 0 is the reaction day.")
                st.altair_chart(pc, width="stretch")
            else:
                st.caption("Daily price data was not found, so the day-by-day path is not shown.")
            st.markdown("**Each event on a timeline**")
            st.caption("Each dot is one event.""")


def apply(path):
    p = pathlib.Path(path)
    t = p.read_text(encoding="utf-8")
    if "def path_chart" in t:
        raise SystemExit("already patched")
    for old, new in PAIRS:
        if t.count(old) != 1:
            raise SystemExit("NOT FOUND in the app file: " + old[:60].replace("\n", " ") + " - paste me the file")
        t = t.replace(old, new)
    p.write_text(t, encoding="utf-8")
    print(path, "patched")


if __name__ == "__main__":
    apply(sys.argv[1] if len(sys.argv) > 1 else "app/streamlit_app.py")
