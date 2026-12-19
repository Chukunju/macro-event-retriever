"""Tool-calling answer loop. The model decides which tools to call; every number comes from tool results,
and the final answer goes through the same claim, citation, count and scope checks as answer_v2."""
import json

from src.generation.answer_v2 import CLAIMS_ADDENDUM
from src.generation.claims import parse_structured, verify_claims
from src.generation.counts import check_counts, check_scope
from src.generation.prompt import SYSTEM_PROMPT
from src.generation.validator import validate_answer

TOOL_ADDENDUM = """

TOOL MODE: no records are supplied up front. You have three tools: search_events, get_reaction_stats and compare_situations.
Always call at least one tool before answering. Use search_events for a single situation and compare_situations for two situations.
compare_situations already searches both situations, so do not call search_events again for the same situations.
After compare_situations, state the median_difference values from its result and say which situation is "a" and which is "b".
The tool results play the role of the RECORDS and statistics block described above, and everything you say must come from them.
Statistics returned by a tool cover only the event ids that tool lists (stats_cover_n), never all matching events, so say that, and a sentence based on them must cite those event ids.
n_matching_events is the total number of matching events in the database; the events shown are examples.
Use at most 4 tool calls. When you have what you need, stop calling tools and respond with the single JSON object described above."""

AGENT_SYSTEM = SYSTEM_PROMPT + TOOL_ADDENDUM + CLAIMS_ADDENDUM

RETRY_HINT = ("\nFix every problem and return the JSON object only. Every sentence with numbers must end with the event IDs it "
              "relies on in square brackets. If a count is flagged, call the events shown \"the N retrieved events\". "
              "Statistics cover only the events shown by the tools, never \"all matching events\".")


def _totals(name, res):
    if name == "search_events" and "n_matching_events" in res:
        return {res["n_matching_events"]}
    if name == "compare_situations" and "a" in res:
        return {res["a"]["n_matching_events"], res["b"]["n_matching_events"]}
    return set()


def _checks(text, tools, sources, totals, use_base_validator):
    ans, err = parse_structured(text)
    schema_errs, claim_errs, base_errs, count_errs = ([err] if err else []), [], [], []
    if ans is not None:
        ids = list(tools.seen)
        claim_errs = verify_claims(ans.claims, tools.seen, ids)
        if use_base_validator:
            rep = validate_answer({"summary": ans.summary, "cited_events": ans.cited_events,
                                   "limitations": ans.limitations}, "\n".join(sources), ids)
            base_errs = list(rep.errors)
        both = ans.summary + " " + ans.limitations
        count_errs = check_counts(both, totals or None) + check_scope(both)
    return ans, schema_errs, claim_errs, base_errs, count_errs


def run_agent(question, step, tools, max_tool_rounds=4, max_attempts=2, use_base_validator=True):
    """step(system, messages, allow_tools) -> (text, [(tool_name, args)], raw_model_turn)."""
    messages = [{"role": "user", "text": f"Question: {question}"}]
    log, sources, totals = [], [], set()
    rounds = attempts = 0
    first, ans, errors = None, None, []
    while True:
        allow = rounds < max_tool_rounds
        text, calls, raw = step(AGENT_SYSTEM, messages, allow)
        if calls and allow:
            messages.append({"role": "model", "raw": raw, "text": text})
            results = []
            for name, args in calls:
                res = tools.call(name, args)
                log.append({"name": name, "args": args, "error": "error" in res})
                sources.append(json.dumps(res, ensure_ascii=False))
                totals |= _totals(name, res)
                results.append((name, res))
            messages.append({"role": "tool", "results": results})
            rounds += 1
            continue
        attempts += 1
        ans, s_e, c_e, b_e, n_e = _checks(text, tools, sources, totals, use_base_validator)
        t_e = [] if log else ["no tool was called; call a tool and answer only from its results"]
        errors = s_e + c_e + b_e + n_e + t_e
        if attempts == 1:
            first = {"schema": s_e, "claims": c_e, "base": b_e, "counts": n_e, "no_tool": t_e}
        if not errors or attempts >= max_attempts:
            break
        messages.append({"role": "model", "raw": raw, "text": text})
        messages.append({"role": "user", "text": "Your previous answer failed these checks:\n"
                         + "\n".join(f"- {e}" for e in errors) + RETRY_HINT})
        if log:
            rounds = max_tool_rounds
    return {
        "summary": ans.summary if ans else "The model did not return a usable answer.",
        "cited_events": ans.cited_events if ans else [],
        "limitations": ans.limitations if ans else "",
        "claims": [c.model_dump() for c in ans.claims] if ans else [],
        "retrieved_events": list(tools.seen),
        "verified": not errors, "errors": errors, "attempts": attempts, "first_attempt": first,
        "tool_calls": log, "tool_rounds": rounds,
    }