import json
from types import SimpleNamespace as NS

import pytest

from src.generation.agent import run_agent
from src.generation.agent_graph import GraphAgent, sqlite_checkpointer
from src.generation.tools import EventTools

try:
    from langgraph.checkpoint.memory import InMemorySaver
except ImportError:
    from langgraph.checkpoint.memory import MemorySaver as InMemorySaver

A = [("FOMC-2022-06-15", {"SPY_d0_pct": 1.0, "US10Y_d0_bp": -8.8}),
     ("FOMC-2022-09-21", {"SPY_d0_pct": -2.0, "US10Y_d0_bp": -6.1})]


def fake_retrieve(query, col, emb, k=5):
    parsed = NS(event_type="FOMC", surprise_label=None, fed_regime=None, direction="hike",
                target_bp=None, target_yoy=None, target_mom=None, recent=False)
    return NS(precedents=[NS(event_id=i, metadata=m, context_text=f"[{i}] record") for i, m in A],
              exact_matches=41, relaxed=False, parsed=parsed, all_matches=[m for _, m in A])


def tools():
    return EventTools(retrieve_fn=fake_retrieve, meta_loader=lambda ids: {i: m for i, m in A if i in ids})


def final(value=1.0):
    return json.dumps({"summary": "The S&P 500 moved +1.00% on the day [FOMC-2022-06-15].",
                       "cited_events": ["FOMC-2022-06-15"], "limitations": "",
                       "claims": [{"event_id": "FOMC-2022-06-15", "metric": "SPY", "window": "d0", "value": value}]})


SEARCH = ("", [("search_events", {"query": "Fed hike", "k": 2})], None)


class Script:
    def __init__(self, items):
        self.items, self.calls = list(items), []

    def __call__(self, system, messages, allow_tools):
        self.calls.append((list(messages), allow_tools))
        item = self.items.pop(0)
        return item if isinstance(item, tuple) else (item, [], None)


def agent(script, saver=None):
    return GraphAgent(script, tools(), saver or InMemorySaver(), use_base_validator=False, autocite=False)


SCRIPTS = {
    "ok": lambda: [SEARCH, final()],
    "wrong_claim_retry": lambda: [SEARCH, final(3.0), final(1.0)],
    "no_tool_retry": lambda: [final(), SEARCH, final()],
    "fail_twice": lambda: [SEARCH, final(3.0), final(3.0)],
}


def _key(r):
    return (r["verified"], r["attempts"], r["errors"], [c["name"] for c in r["tool_calls"]], r["summary"])


@pytest.mark.parametrize("name", list(SCRIPTS))
def test_graph_matches_the_plain_loop(name):
    loop = run_agent("q", Script(SCRIPTS[name]()), tools(), use_base_validator=False, autocite=False)
    graph = agent(Script(SCRIPTS[name]())).ask("q")
    assert _key(graph) == _key(loop)


def test_follow_up_sees_the_earlier_verified_answer():
    s = Script([SEARCH, final(), SEARCH, final()])
    a = agent(s)
    a.ask("first question", thread_id="t1")
    a.ask("now compare that to 2022", thread_id="t1")
    msg = s.calls[2][0][0]["text"]
    assert "Earlier in this conversation" in msg and "+1.00%" in msg
    assert "Current question: now compare that to 2022" in msg
    assert len(a.history("t1")) == 2


def test_threads_do_not_share_memory():
    s = Script([SEARCH, final(), SEARCH, final()])
    a = agent(s)
    a.ask("a", thread_id="t1")
    a.ask("b", thread_id="t2")
    assert "Earlier in this conversation" not in s.calls[2][0][0]["text"]
    assert len(a.history("t1")) == 1 and len(a.history("t2")) == 1


def test_unverified_answers_are_not_used_as_memory():
    s = Script([SEARCH, final(3.0), final(3.0), SEARCH, final()])
    a = agent(s)
    assert not a.ask("q1", thread_id="t")["verified"]
    a.ask("q2", thread_id="t")
    assert "Earlier in this conversation" not in s.calls[3][0][0]["text"]
    assert [h["verified"] for h in a.history("t")] == [False, True]


def _close(saver):
    conn = getattr(saver, "conn", None)
    if conn is not None:
        conn.close()


def test_sqlite_memory_survives_a_restart(tmp_path):
    path = str(tmp_path / "mem.sqlite")
    saver = sqlite_checkpointer(path)
    agent(Script([SEARCH, final()]), saver).ask("first", thread_id="t")
    _close(saver)
    saver2 = sqlite_checkpointer(path)
    s2 = Script([SEARCH, final()])
    a2 = agent(s2, saver2)
    a2.ask("second", thread_id="t")
    assert "Earlier in this conversation" in s2.calls[0][0][0]["text"]
    assert len(a2.history("t")) == 2
    _close(saver2)