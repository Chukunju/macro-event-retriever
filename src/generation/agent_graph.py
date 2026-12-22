"""LangGraph version of the tool-calling agent loop, with per-thread memory.
Same work as agent.run_agent (model -> tools -> model -> validate -> retry), written as a graph so the loop is
explicit and checkpointed. The persisted state holds only serialisable values: the conversation history
(question, answer, event ids, verified) and the outcome of the current turn. The model's raw turns live in a
per-turn scratch object, so a turn is not resumable mid-way, but memory persists between turns."""
import json
import os
from types import SimpleNamespace
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from src import config
from src.generation.agent import AGENT_SYSTEM, RETRY_HINT, _all_scope, _checks, _totals

MEMORY_TURNS = 3


class AgentState(TypedDict, total=False):
    question: str
    history: list
    attempts: int
    rounds: int
    errors: list
    first_attempt: dict
    result: dict


def _fresh():
    return SimpleNamespace(messages=[], log=[], sources=[], totals=set(), all_scope=False,
                           text="", calls=[], raw=None, allow=True, done=False, ans=None, errors=[], fixed=[])


def build_graph(step, tools, checkpointer=None, max_tool_rounds=4, max_attempts=2,
                use_base_validator=True, autocite=None):
    if autocite is None:
        autocite = os.environ.get("AGENT_AUTOCITE") == "1"
    box = {"s": _fresh()}

    def start(state):
        s = box["s"] = _fresh()
        history = [h for h in (state.get("history") or []) if h.get("verified")][-MEMORY_TURNS:]
        tools.preload([i for h in history for i in h["event_ids"]])
        q = state["question"]
        if history:
            ctx = "\n".join(f"- Question: {h['q']}\n  Answer: {h['summary']}" for h in history)
            text = ("Earlier in this conversation (verified answers only; use them to understand the follow-up, "
                    "and still call a tool for any new figure):\n" + ctx + f"\n\nCurrent question: {q}")
            s.sources = [h["summary"] for h in history]
        else:
            text = f"Question: {q}"
        s.messages = [{"role": "user", "text": text}]
        return {"attempts": 0, "rounds": 0, "errors": [], "first_attempt": None}

    def model(state):
        s = box["s"]
        s.allow = state["rounds"] < max_tool_rounds
        s.text, s.calls, s.raw = step(AGENT_SYSTEM, s.messages, s.allow)
        return {"attempts": state["attempts"]}

    def after_model(state):
        s = box["s"]
        return "tools" if (s.calls and s.allow) else "validate"

    def run_tools(state):
        s = box["s"]
        s.messages.append({"role": "model", "raw": s.raw, "text": s.text})
        results = []
        for name, args in s.calls:
            res = tools.call(name, args)
            s.log.append({"name": name, "args": args, "error": "error" in res})
            s.sources.append(json.dumps(res, ensure_ascii=False))
            s.totals |= _totals(name, res)
            s.all_scope = s.all_scope or _all_scope(res)
            results.append((name, res))
        s.messages.append({"role": "tool", "results": results})
        return {"rounds": state["rounds"] + 1}

    def validate(state):
        s = box["s"]
        attempts = state["attempts"] + 1
        ans, s_e, c_e, b_e, n_e, fixed = _checks(s.text, tools, s.sources, s.totals, s.all_scope,
                                                 use_base_validator, autocite)
        t_e = [] if s.log else ["no tool was called; call a tool and answer only from its results"]
        errors = s_e + c_e + b_e + n_e + t_e
        first = ({"schema": s_e, "claims": c_e, "base": b_e, "counts": n_e, "no_tool": t_e}
                 if attempts == 1 else state.get("first_attempt"))
        s.ans, s.errors, s.fixed = ans, errors, fixed
        s.done = (not errors) or attempts >= max_attempts
        update = {"attempts": attempts, "errors": errors, "first_attempt": first}
        if s.done:
            result = {
                "summary": ans.summary if ans else "The model did not return a usable answer.",
                "cited_events": ans.cited_events if ans else [],
                "limitations": ans.limitations if ans else "",
                "claims": [c.model_dump() for c in ans.claims] if ans else [],
                "retrieved_events": list(tools.seen),
                "verified": not errors, "errors": errors, "attempts": attempts, "first_attempt": first,
                "tool_calls": s.log, "tool_rounds": state["rounds"], "autocited": fixed,
            }
            update["result"] = result
            update["history"] = list(state.get("history") or []) + [{
                "q": state["question"], "summary": result["summary"], "limitations": result["limitations"],
                "event_ids": list(tools.seen), "verified": not errors}]
        return update

    def after_validate(state):
        return "end" if box["s"].done else "retry"

    def retry(state):
        s = box["s"]
        s.messages.append({"role": "model", "raw": s.raw, "text": s.text})
        s.messages.append({"role": "user", "text": "Your previous answer failed these checks:\n"
                           + "\n".join(f"- {e}" for e in s.errors) + RETRY_HINT})
        return {"rounds": max_tool_rounds if s.log else state["rounds"]}

    g = StateGraph(AgentState)
    g.add_node("start", start)
    g.add_node("model", model)
    g.add_node("tools", run_tools)
    g.add_node("validate", validate)
    g.add_node("retry", retry)
    g.add_edge(START, "start")
    g.add_edge("start", "model")
    g.add_conditional_edges("model", after_model, {"tools": "tools", "validate": "validate"})
    g.add_edge("tools", "model")
    g.add_conditional_edges("validate", after_validate, {"retry": "retry", "end": END})
    g.add_edge("retry", "model")
    return g.compile(checkpointer=checkpointer)


class GraphAgent:
    def __init__(self, step, tools, checkpointer=None, **kw):
        self.graph = build_graph(step, tools, checkpointer, **kw)

    @staticmethod
    def _cfg(thread_id):
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": 40}

    def ask(self, question, thread_id="default"):
        return self.graph.invoke({"question": question}, self._cfg(thread_id))["result"]

    def history(self, thread_id="default"):
        return list(self.graph.get_state(self._cfg(thread_id)).values.get("history", []))


def sqlite_checkpointer(path=None):
    import sqlite3
    from langgraph.checkpoint.sqlite import SqliteSaver
    path = path or str(config.ROOT / "memory" / "agent_memory.sqlite")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    return SqliteSaver(sqlite3.connect(path, check_same_thread=False))