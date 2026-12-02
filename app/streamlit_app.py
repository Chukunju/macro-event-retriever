import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src import config
from src.api.question_builder import (DIRECTION_OPTIONS, REGIME_OPTIONS, SIZE_OPTIONS, SURPRISE_OPTIONS,
                                      build_question)

PALETTES = {
    "Red / green (standard)": {"neg": "#B91C1C", "pos": "#15803D", "mid": "#F1F5F9", "mid_chart": "#CBD5E1"},
    "Blue / orange (colour-blind friendly)": {"neg": "#C2410C", "pos": "#1D4ED8", "mid": "#F1F5F9",
                                              "mid_chart": "#CBD5E1"},
}
NEUTRAL = "#64748B"
ASSETS = {"S&P 500": ("SPY", "pct"), "10-year Treasury yield": ("US10Y", "bp"),
          "US dollar index": ("DXY", "pct"), "Gold (GLD)": ("GOLD", "pct")}
HORIZONS = {"Day 0 (the day of the event)": 0, "After 5 trading days": 5, "After 20 trading days": 20}
EXAMPLES = {
    "Hot CPI, Fed hiking": "How did markets react the last time CPI came in hot while the Fed was hiking?",
    "Cold CPI, Fed cutting": "How did markets react when CPI came in cold while the Fed was cutting?",
    "75 bp hikes": "What happened when the Fed hiked rates by 75 basis points?",
    "Inflation near 9%": "How did markets react when CPI came in hot with inflation around 9%?",
    "Latest Fed cut": "The most recent time the Fed cut rates",
}
NICE = {"event_id": "Event", "event_date": "Date", "event_type": "Type", "surprise_label": "CPI vs recent trend",
        "fed_regime": "Fed stance", "cpi_yoy_pct": "Annual inflation %", "cpi_mom_pct": "Monthly CPI %",
        "surprise_pp": "Surprise (pp)", "direction": "Fed move", "change_bp": "Change (bp)",
        "fed_target": "Fed target %", "latest_cpi_yoy_pct": "Inflation then %"}
CSS = """
<style>
.kpi {background:#fff;border:1px solid #E2E8F0;border-radius:12px;padding:14px 16px;
      box-shadow:0 1px 2px rgba(15,23,42,.06);}
.kpi-l {font-size:.74rem;color:#64748B;text-transform:uppercase;letter-spacing:.05em;}
.kpi-v {font-size:1.65rem;font-weight:700;line-height:1.35;}
.kpi-s {font-size:.8rem;color:#64748B;}
</style>
"""

st.set_page_config(page_title="Macro Event Impact Retriever", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the embedding model and event index...")
def load_resources():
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


def mix(c1: str, c2: str, t: float) -> str:
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def shade(v, scale, pal):
    if v is None or pd.isna(v):
        return ""
    t = min(abs(v) / scale, 1.0) * 0.9
    return f"background-color: {mix(pal['mid'], pal['pos'] if v > 0 else pal['neg'], t)}; color: #0F172A"


def sign_color(v, pal):
    return pal["pos"] if v > 0 else pal["neg"] if v < 0 else NEUTRAL


def kpi(label, value, sub="", color="#0F172A"):
    return (f'<div class="kpi"><div class="kpi-l">{label}</div>'
            f'<div class="kpi-v" style="color:{color}">{value}</div><div class="kpi-s">{sub}</div></div>')


def fmt(v, kind):
    return f"{v:+.2f}%" if kind == "pct" else f"{v:+.1f} bp"


def scatter(d, label, shown_ids, pal):
    d = d.copy()
    d["shown"] = d["event_id"].isin(shown_ids)
    lim = max(float(d["value"].abs().quantile(0.95)), 1e-9)
    points = alt.Chart(d).mark_point(filled=True, size=110, opacity=0.95).encode(
        x=alt.X("event_date:T", title="Event date"),
        y=alt.Y("value:Q", title=label),
        color=alt.Color("value:Q", legend=None, scale=alt.Scale(
            domain=[-lim, 0, lim], range=[pal["neg"], pal["mid_chart"], pal["pos"]], clamp=True)),
        stroke=alt.condition("datum.shown", alt.value("#0F172A"), alt.value("white")),
        strokeWidth=alt.condition("datum.shown", alt.value(2.5), alt.value(0.5)),
        tooltip=[alt.Tooltip("event_id", title="Event"), alt.Tooltip("event_date:T", title="Date"),
                 alt.Tooltip("value:Q", title=label, format="+.2f")],
    ).interactive()
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(strokeDash=[4, 4], color=NEUTRAL).encode(y="y:Q")
    return (points + zero).properties(height=340)


def histogram(d, label, pal):
    counts, edges = np.histogram(d["value"], bins=int(min(20, max(5, len(d) // 3))))
    h = pd.DataFrame({"start": edges[:-1], "end": edges[1:], "count": counts})
    h["centre"] = (h["start"] + h["end"]) / 2
    return alt.Chart(h).mark_bar().encode(
        x=alt.X("start:Q", bin="binned", title=label), x2="end:Q",
        y=alt.Y("count:Q", title="Number of events"),
        color=alt.condition("datum.centre > 0", alt.value(pal["pos"]), alt.value(pal["neg"])),
        tooltip=[alt.Tooltip("start:Q", format="+.2f", title="From"), alt.Tooltip("end:Q", format="+.2f", title="To"),
                 alt.Tooltip("count:Q", title="Events")],
    ).properties(height=260)


def legend_html(pal):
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


def styled_table(df, pal):
    d = df.dropna(axis=1, how="all").copy()
    react = [c for c in d.columns if c.startswith(("SPY_", "US10Y_", "DXY_", "GOLD_"))]
    fmts = {c: ("{:+.1f}" if c.startswith("US10Y_") else "{:+.2f}") for c in react}
    for c in d.columns:
        if c in ("cpi_yoy_pct", "cpi_mom_pct", "fed_target", "latest_cpi_yoy_pct"):
            fmts[c] = "{:.2f}"
        elif c in ("surprise_pp", "change_bp"):
            fmts[c] = "{:+.2f}" if c == "surprise_pp" else "{:+.0f}"
    names = {c: NICE.get(c, c.replace("_d0_", " day 0 ").replace("_d5_", " 5d ").replace("_d20_", " 20d ")
                         .replace("_pct", " %").replace("_bp", " bp").replace("SPY", "S&P 500")
                         .replace("US10Y", "10y yield").replace("DXY", "Dollar").replace("GOLD", "Gold"))
             for c in d.columns}
    sty = d.style.format(fmts, na_rep="")
    for c in react:
        scale = max(float(d[c].abs().quantile(0.9)), 1e-9)
        sty = sty.map(lambda v, s=scale: shade(v, s, pal), subset=[c])
    sty = sty.relabel_index([names[c] for c in d.columns], axis=1)
    return sty


def show_result(r: dict):
    pal = PALETTES[st.sidebar.selectbox("Colour scheme", list(PALETTES))]
    st.sidebar.header("Explore the events")
    asset = st.sidebar.selectbox("Market", list(ASSETS))
    horizon = st.sidebar.selectbox("Time window", list(HORIZONS))
    prefix, kind = ASSETS[asset]
    col = f"{prefix}_d{HORIZONS[horizon]}_{kind}"
    label = f"{asset} move, {horizon.split(' (')[0].lower()} ({'%' if kind == 'pct' else 'bp'})"

    full = pd.DataFrame(r["matches"])
    if not full.empty:
        full["event_date"] = pd.to_datetime(full["event_date"])
        lo, hi = int(full["event_date"].dt.year.min()), int(full["event_date"].dt.year.max())
        years = st.sidebar.slider("Years", lo, hi, (lo, hi)) if lo < hi else (lo, hi)
        sel = full[full["event_date"].dt.year.between(*years)]
    else:
        sel = full

    interp = r["interpreted"]
    line = f"**Interpreted as:** filters = {interp['filters']}"
    if interp["targets"]:
        line += f"; preferred values = {interp['targets']}"
    st.markdown(line)
    if r["relaxed"]:
        st.warning("Too few events matched every filter, so these were relaxed: " + ", ".join(r["relaxed"]))

    d = pd.DataFrame()
    if col in sel:
        d = sel.dropna(subset=[col]).assign(value=lambda x: x[col])
    if len(d):
        up, med = int((d["value"] > 0).sum()), float(d["value"].median())
        cards = st.columns(4)
        cards[0].markdown(kpi("Events in view", f"{len(d)}", f"of {r['exact_matches']} that match"),
                          unsafe_allow_html=True)
        cards[1].markdown(kpi("Typical move (median)", fmt(med, kind), label, sign_color(med, pal)),
                          unsafe_allow_html=True)
        cards[2].markdown(kpi("Rose vs fell", f"{up} / {len(d) - up}", f"{up / len(d):.0%} of events rose",
                              pal["pos"] if up > len(d) - up else pal["neg"] if up < len(d) - up else NEUTRAL),
                          unsafe_allow_html=True)
        cards[3].markdown(kpi("Worst to best", f"{fmt(d['value'].min(), kind)} to {fmt(d['value'].max(), kind)}",
                              "full range"), unsafe_allow_html=True)
        st.markdown(legend_html(pal), unsafe_allow_html=True)
    elif r["matches"]:
        st.info("No events in the selected years have data for this market and time window.")
    if r.get("from_cache"):
        st.caption("Loaded from this session's cache, so no new AI call was made.")

    t_answer, t_explore, t_table, t_help = st.tabs(["Answer", "Explore", "Event table", "How to read this"])

    with t_answer:
        if r.get("answer_error"):
            st.error("The AI summary could not be generated (the language model was unavailable), but the events "
                     f"below are still valid. Use the other tabs to explore them.\n\n{r['answer_error']}")
        ans = r.get("answer")
        if ans:
            v = ans["validation"]
            if v["ok"]:
                st.success(f"Validated: every cited event was retrieved and every number appears in the source "
                           f"records ({v['attempts']} attempt(s)).")
                if v.get("first_attempt_errors"):
                    st.caption("The first draft failed the automatic check and was regenerated: "
                               + "; ".join(v["first_attempt_errors"]))
            else:
                st.error("NOT VERIFIED. Treat this answer with caution. Problems: " + "; ".join(v["errors"]))
            with st.container(border=True):
                st.write(ans["summary"])
            if ans["limitations"]:
                st.caption("Limitations: " + ans["limitations"])
        elif not r.get("answer_error"):
            st.info("You chose to skip the AI summary. The events are in the Explore and Event table tabs.")
        st.subheader(f"Example events ({len(r['precedents'])})")
        if r["precedents"]:
            example_cards(r["precedents"], col, kind, pal)
        for p in r["precedents"]:
            with st.expander(f"{p['event_id']}  |  {p.get('event_date', '')}"):
                st.code(p["context_text"], language=None)

    with t_explore:
        if len(d):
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
            st.caption("Each dot is one event. Colour shows the size and direction of the move. Dark outlines mark "
                       "the example events used in the answer. Drag to pan, scroll to zoom, hover for details.")
            st.altair_chart(scatter(d, label, {p["event_id"] for p in r["precedents"]}, pal), width="stretch")
            st.markdown("**How the moves were distributed**")
            st.altair_chart(histogram(d, label, pal), width="stretch")
        else:
            st.info("Nothing to chart for this selection.")

    with t_table:
        if len(sel):
            st.caption("Colour shows the size and direction of each market move. Click a column header to sort.")
            st.dataframe(styled_table(sel.assign(event_date=sel["event_date"].dt.strftime("%Y-%m-%d")), pal),
                         hide_index=True, width="stretch")
            st.download_button("Download these events as CSV", sel.to_csv(index=False),
                               file_name="matching_events.csv", mime="text/csv")

    with t_help:
        st.markdown(
            "**Day 0** is the move from the previous close to the close on the day of the event. "
            "**After 5 or 20 trading days** is the total move since that previous close.\n\n"
            "**bp** means basis points: 100 bp is 1 percentage point of yield.\n\n"
            "**Hot, cold, in line** compare a CPI report with the average of the previous six reports. This is a "
            "stand-in for analyst forecasts, which are not in the data.\n\n"
            "**Validated** means an automatic check confirmed that every cited event was retrieved and every "
            "number in the summary appears in the source records. It does not check that the interpretation is "
            "right.\n\n"
            "**Limits:** this describes what happened after past events. It is not a forecast, and a handful of "
            "events is not a rule. Fed events are the days the rate target changed, so meetings where the Fed held "
            "rates are not included.")


st.title("Macro Event Impact Retriever")
st.write("See how markets reacted to past US inflation reports and Federal Reserve rate changes. Every number in "
         "the summary comes from a dated record, and an automatic check verifies it.")
st.caption("Past reactions only, not a forecast or investment advice. Data: FRED and Yahoo Finance.")

mode = st.radio("How would you like to ask?", ["Pick from options", "Type a question"], horizontal=True)
question, run = "", None

if mode == "Pick from options":
    c1, c2, c3 = st.columns(3)
    what = c1.selectbox("What happened?", ["CPI inflation report", "Fed rate change"])
    if what == "CPI inflation report":
        surprise = SURPRISE_OPTIONS[c2.selectbox("CPI compared with the recent trend", list(SURPRISE_OPTIONS))]
        regime = REGIME_OPTIONS[c3.selectbox("What was the Fed doing?", list(REGIME_OPTIONS))]
        direction = size = None
    else:
        direction = DIRECTION_OPTIONS[c2.selectbox("Fed move", list(DIRECTION_OPTIONS))]
        size = SIZE_OPTIONS[c3.selectbox("Size", list(SIZE_OPTIONS))]
        surprise = regime = None
    o1, o2 = st.columns(2)
    recent = o1.checkbox("Only the most recent matches")
    inflation = o2.slider("Annual inflation (%)", -2.0, 10.0, 3.0, 0.5) \
        if o2.checkbox("Prefer events near an inflation level") else None
    question = build_question("CPI" if what == "CPI inflation report" else "FOMC", surprise=surprise, regime=regime,
                              direction=direction, size_bp=size, inflation=inflation, recent=recent)
    st.caption(f"We will ask: *{question}*")
else:
    cols = st.columns(len(EXAMPLES))
    for i, (name, text) in enumerate(EXAMPLES.items()):
        if cols[i].button(name, key=f"ex{i}", width="stretch"):
            st.session_state["typed"] = text
            run = (text, True)
    question = st.text_input("Your question", key="typed",
                             placeholder="e.g. How did markets react when CPI came in hot?")

b1, b2 = st.columns(2)
if b1.button("Ask with AI summary", type="primary", key="ask_ai", width="stretch") and question.strip():
    run = (question.strip(), True)
if b2.button("Show events instantly (no AI)", key="ask_fast", width="stretch") and question.strip():
    run = (question.strip(), False)

if run:
    try:
        with st.spinner("Finding the matching events" + (" and writing the answer (up to a minute if the AI "
                                                          "service is busy)..." if run[1] else "...")):
            st.session_state["result"] = call_backend(run[0], 5, run[1])
    except Exception as e:
        st.session_state.pop("result", None)
        st.error(f"Something went wrong: {type(e).__name__}: {str(e)[:200]}. Have you built the index "
                 "(python run_index.py)?")

if "result" in st.session_state:
    show_result(st.session_state["result"])
