import json
from src.generation.answer_v2 import answer_with_claims
from src.generation.counts import check_counts


def test_consistent_total_passes():
    assert check_counts("Across all 41 matching events the median was +0.15%.", 41) == []


def test_catches_the_original_contradiction():
    errs = check_counts("The statistics cover all 5 matching events and the records are examples.", 41)
    assert len(errs) == 1 and "says 5" in errs[0]


def test_out_of_total_is_checked():
    assert check_counts("Only 5 example events were retrieved out of 41 total matching events.", 41) == []
    assert check_counts("Only 5 example events were retrieved out of 40 total matching events.", 41)


def test_stat_denominators_are_not_counts_of_matching_events():
    assert check_counts("The move was up in 58 of 106 events.", 41) == []


def test_unknown_total_skips_check():
    assert check_counts("all 5 matching events", None) == []


META = {"CPI-2000-01-14": {"SPY_d0_pct": 1.3578}}
IDS = ["CPI-2000-01-14"]
CLAIM = [{"event_id": "CPI-2000-01-14", "metric": "SPY", "window": "d0", "value": 1.36}]


def _ans(extra):
    return json.dumps({"summary": "The S&P 500 moved +1.36% on the day [CPI-2000-01-14]." + extra,
                       "cited_events": IDS, "limitations": "", "claims": CLAIM})


class Seq:
    def __init__(self, outs):
        self.outs, self.users = list(outs), []

    def __call__(self, system, user, *a, **k):
        self.users.append(user)
        return self.outs.pop(0)


def test_count_contradiction_triggers_retry():
    llm = Seq([_ans(" The statistics cover all 5 matching events [CPI-2000-01-14]."), _ans("")])
    r = answer_with_claims("msg", IDS, META, llm, use_base_validator=False, n_matching=41)
    assert r["verified"] and r["attempts"] == 2
    assert len(r["first_attempt"]["counts"]) == 1
    assert "retrieved events" in llm.users[1]


def test_without_a_known_total_nothing_is_flagged():
    r = answer_with_claims("msg", IDS, META, Seq([_ans(" It covers all 5 matching events [CPI-2000-01-14].")]),
                           use_base_validator=False)
    assert r["verified"] and r["attempts"] == 1

from src.generation.counts import check_scope


def test_counts_accept_any_of_several_totals():
    t = "Of 118 total matching events and 106 matching events, five each were shown."
    assert check_counts(t, {118, 106}) == []
    assert check_counts("There were 50 matching events.", {118, 106})


def test_scope_flags_all_matching_events_for_statistics():
    assert check_scope("Comparing the two situations across all matching database events shows differences.")
    assert check_scope("The statistics cover all 118 matching events.")


def test_scope_does_not_flag_honest_limitation():
    assert check_scope("The statistics cover 5 hot CPI events out of 118 total matching events.") == []
    assert check_scope("Only 5 of the 118 matching events were shown.") == []
