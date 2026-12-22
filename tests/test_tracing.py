import json
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("opentelemetry.sdk")
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from src.generation.agent_graph import GraphAgent
from src.generation.tools import EventTools
from src.observability import tracing

try:
    from langgraph.checkpoint.memory import InMemorySaver
except ImportError:
    from langgraph.checkpoint.memory import MemorySaver as InMemorySaver

A = [("FOMC-2022-06-15", {"SPY_d0_pct": 1.0}), ("FOMC-2022-09-21", {"SPY_d0_pct": -2.0})]


def fake_retrieve(query, col, emb, k=5):
    parsed = NS(event_type="FOMC", surprise_label=None, fed_regime=None, direction="hike",
                target_bp=None, target_yoy=None, target_mom=None, recent=False)
    return NS(precedents=[NS(event_id=i, metadata=m, context_text=f"[{i}] record") for i, m in A],
              exact_matches=41, relaxed=False, parsed=parsed, all_matches=[m for _, m in A])


def final(value=1.0):
    return json.dumps({"summary": "The S&P 500 moved +1.00% on the day [FOMC-2022-06-15].",
                       "cited_events": ["FOMC-2022-06-15"], "limitations": "",
                       "claims": [{"event_id": "FOMC-2022-06-15", "metric": "SPY", "window": "d0", "value": value}]})


SEARCH = ("", [("search_events", {"query": "Fed hike", "k": 2})], None)


class Script:
    def __init__(self, items):
        self.items = list(items)

    def __call__(self, system, messages, allow_tools):
        item = self.items.pop(0)
        return item if isinstance(item, tuple) else (item, [], None)


def run_turn(items):
    tools = EventTools(retrieve_fn=fake_retrieve, meta_loader=lambda ids: {})
    agent = GraphAgent(Script(items), tools, InMemorySaver(), use_base_validator=False, autocite=False)
    return agent.ask("q", thread_id="t")


@pytest.fixture(autouse=True)
def _reset():
    yield
    tracing.disable()


def traced(items):
    exp = InMemorySpanExporter()
    tracing.setup_tracing(exporter=exp)
    run_turn(items)
    return exp.get_finished_spans()


def test_a_turn_produces_root_node_and_tool_spans():
    names = [s.name for s in traced([SEARCH, final()])]
    for n in ("agent.ask", "agent.start", "agent.model", "agent.tools", "agent.tool_call", "agent.validate"):
        assert n in names
    assert names.count("agent.model") == 2


def test_node_spans_are_children_of_the_root_and_tool_calls_of_the_tools_node():
    spans = traced([SEARCH, final()])
    root = next(s for s in spans if s.name == "agent.ask")
    nodes = [s for s in spans if s.name.startswith("agent.") and s.name not in ("agent.ask", "agent.tool_call")]
    assert nodes and all(s.parent.span_id == root.context.span_id for s in nodes)
    tools_span = next(s for s in spans if s.name == "agent.tools")
    call = next(s for s in spans if s.name == "agent.tool_call")
    assert call.parent.span_id == tools_span.context.span_id
    assert len({s.context.trace_id for s in spans}) == 1


def test_root_span_records_the_outcome():
    root = next(s for s in traced([SEARCH, final()]) if s.name == "agent.ask")
    a = root.attributes
    assert a["verified"] is True and a["attempts"] == 1 and a["n_tool_calls"] == 1 and a["thread_id"] == "t"


def test_failed_turn_is_recorded_as_not_verified():
    spans = traced([SEARCH, final(3.0), final(3.0)])
    root = next(s for s in spans if s.name == "agent.ask")
    assert root.attributes["verified"] is False and root.attributes["error_count"] > 0
    assert sum(s.name == "agent.validate" for s in spans) == 2


def test_jsonl_exporter_writes_one_line_per_span(tmp_path):
    path = tmp_path / "spans.jsonl"
    tracing.setup_tracing(exporter=tracing.JsonlSpanExporter(path))
    run_turn([SEARCH, final()])
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert {"agent.ask", "agent.tool_call"} <= {r["name"] for r in rows}
    assert all({"trace_id", "span_id", "duration_ms", "attributes"} <= set(r) for r in rows)


def test_tracing_off_is_harmless():
    tracing.disable()
    assert run_turn([SEARCH, final()])["verified"]