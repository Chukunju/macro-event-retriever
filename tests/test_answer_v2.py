import json
from src.generation.answer_v2 import answer_with_claims

META = {"CPI-2000-01-14": {"SPY_d0_pct": 1.3578, "SPY_d5_pct": -3.2112}}
IDS = ["CPI-2000-01-14"]
MSG = "Records: [CPI-2000-01-14] S&P 500 (SPY): day 0 +1.36%, 5 trading days -3.21%"


def _answer(value):
    return json.dumps({
        "summary": "The S&P 500 moved +1.36% on the day [CPI-2000-01-14].",
        "cited_events": IDS, "limitations": "One event.",
        "claims": [{"event_id": "CPI-2000-01-14", "metric": "SPY", "window": "d0", "value": value}]})


class Seq:
    def __init__(self, outs):
        self.outs, self.users = list(outs), []

    def __call__(self, system, user, *a, **k):
        self.users.append(user)
        return self.outs.pop(0)


def run(llm):
    return answer_with_claims(MSG, IDS, META, llm, use_base_validator=False)


def test_passes_first_try():
    r = run(Seq([_answer(1.36)]))
    assert r["verified"] and r["attempts"] == 1


def test_retry_fixes_wrong_claim():
    llm = Seq([_answer(3.21), _answer(1.36)])
    r = run(llm)
    assert r["verified"] and r["attempts"] == 2
    assert "stated +3.21" in llm.users[1]


def test_fails_after_retry():
    r = run(Seq([_answer(3.21), _answer(3.21)]))
    assert not r["verified"] and r["errors"]


def test_bad_json_is_retried():
    r = run(Seq(["not json at all", _answer(1.36)]))
    assert r["verified"] and r["attempts"] == 2

def test_first_attempt_errors_are_recorded():
    r = run(Seq([_answer(3.21), _answer(1.36)]))
    assert r["verified"] and r["attempts"] == 2
    assert len(r["first_attempt"]["claims"]) == 1 and not r["first_attempt"]["base"]


from src.generation.answer_v2 import autocite


def test_autocite_adds_ids_to_grounded_uncited_sentence():
    s, fixed = autocite("Reactions were up in 58 of 106 events.", ["CPI-2000-01-14"], "stats: up in 58 of 106 events")
    assert "[CPI-2000-01-14]" in s and len(fixed) == 1


def test_autocite_leaves_ungrounded_numbers_alone():
    s, fixed = autocite("It rose in 77 of 106 events.", ["CPI-2000-01-14"], "stats: up in 58 of 106 events")
    assert fixed == [] and "[" not in s


def test_autocite_skips_sentences_already_cited():
    src = "stats: up in 58 of 106 events"
    s, fixed = autocite("Up in 58 of 106 events [CPI-2000-01-14].", ["CPI-2000-01-14", "CPI-2000-02-14"], src)
    assert fixed == [] and "CPI-2000-02-14" not in s
