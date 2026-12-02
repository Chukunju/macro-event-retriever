import json

from src.generation.prompt import build_user_message
from src.generation.validated import answer_with_validation
from src.generation.validator import validate_answer
from src.retrieval.query_parser import ParsedQuery
from src.retrieval.retriever import Precedent, RetrievalResult

IDS = ["CPI-2022-07-13", "CPI-2022-06-10", "CPI-2023-02-14"]


def _prec(eid, spy0, spy5, spy20, y0, y5, y20):
    meta = {"event_id": eid, "SPY_d0_pct": spy0, "SPY_d5_pct": spy5, "SPY_d20_pct": spy20,
            "US10Y_d0_bp": y0, "US10Y_d5_bp": y5, "US10Y_d20_bp": y20}
    return Precedent(eid, 0.8, 0.8, f"[{eid}] CPI inflation report. Market reaction: SPY day 0 {spy0:+.2f}%", meta)


def _result():
    precs = [_prec(IDS[0], -0.5, 3.0, 10.0, -5.0, 8.0, -17.0),
             _prec(IDS[1], -2.0, -8.0, -4.0, 11.0, 19.0, -9.0),
             _prec(IDS[2], 0.5, 1.0, -10.0, -5.5, 6.0, 14.0)]
    parsed = ParsedQuery(text="q", event_type="CPI", surprise_label="hot", fed_regime="hiking")
    return RetrievalResult(parsed=parsed, exact_matches=3, precedents=precs)


def _source():
    return build_user_message("How did markets react?", _result())


GOOD = {
    "summary": ("The S&P 500 moved -0.50% on day 0 [CPI-2022-07-13]. "
                "Across these events the median day 0 move was -0.50%, ranging from -2.00% to +0.50% "
                "[CPI-2022-07-13][CPI-2022-06-10][CPI-2023-02-14]."),
    "cited_events": IDS,
    "limitations": "Only 3 events were retrieved, so this is a small sample.",
}


def _check(answer):
    return validate_answer(answer, _source(), IDS)


def test_good_answer_passes():
    rep = _check(GOOD)
    assert rep.ok and rep.errors == [] and rep.warnings == []


def test_fabricated_number_is_flagged():
    bad = dict(GOOD, summary=GOOD["summary"].replace("-2.00%", "-3.50%"))
    rep = _check(bad)
    assert not rep.ok and "-3.5" in rep.errors[0]


def test_sign_flip_is_flagged():
    bad = dict(GOOD, summary=GOOD["summary"].replace("+0.50%", "-0.75%"))
    assert not _check(bad).ok
    flipped = dict(GOOD, summary="The S&P 500 moved +2.00% on day 0 [CPI-2022-07-13].")
    assert not _check(flipped).ok


def test_unknown_event_id_is_flagged():
    bad = dict(GOOD, summary=GOOD["summary"].replace("CPI-2022-06-10", "CPI-2019-01-11"))
    rep = _check(bad)
    assert not rep.ok and any("never retrieved" in e for e in rep.errors)


def test_uncited_numeric_sentence_is_flagged():
    bad = dict(GOOD, summary="The S&P 500 moved -0.50% on day 0. Across events the median was -0.50% [CPI-2022-07-13].")
    rep = _check(bad)
    assert not rep.ok and any("no citation" in e for e in rep.errors)


def test_six_month_paraphrase_is_flagged_but_six_releases_is_fine():
    bad = dict(GOOD, limitations="Surprise is measured against a 13-month moving average.")
    assert not _check(bad).ok
    fine = dict(GOOD, limitations="Surprise is measured against the previous six releases.")
    assert _check(fine).ok


def test_event_ids_are_not_read_as_numbers():
    rep = _check(GOOD)
    assert rep.ok


def test_parse_error_is_an_error():
    rep = validate_answer({"parse_error": True, "summary": "prose"}, _source(), IDS)
    assert not rep.ok


class SeqLLM:
    def __init__(self, texts):
        self.texts, self.calls = list(texts), []

    def __call__(self, system, user):
        self.calls.append(user)
        return self.texts[min(len(self.calls) - 1, len(self.texts) - 1)]


def test_retry_repairs_a_bad_answer():
    bad = dict(GOOD, summary=GOOD["summary"].replace("-2.00%", "-3.50%"))
    llm = SeqLLM([json.dumps(bad), json.dumps(GOOD)])
    out = answer_with_validation("How did markets react?", _result(), llm=llm)
    assert out["validation"]["ok"] and out["validation"]["attempts"] == 2
    assert "failed these automatic checks" in llm.calls[1] and "-3.5" in llm.calls[1]


def test_still_bad_after_retry_is_flagged_not_hidden():
    bad = dict(GOOD, summary=GOOD["summary"].replace("-2.00%", "-3.50%"))
    llm = SeqLLM([json.dumps(bad)])
    out = answer_with_validation("How did markets react?", _result(), llm=llm)
    assert out["validation"]["ok"] is False and out["validation"]["attempts"] == 2
    assert out["summary"]


def test_first_attempt_errors_are_recorded_after_a_repair():
    bad = dict(GOOD, summary=GOOD["summary"].replace("-2.00%", "-3.50%"))
    llm = SeqLLM([json.dumps(bad), json.dumps(GOOD)])
    out = answer_with_validation("How did markets react?", _result(), llm=llm)
    assert out["validation"]["ok"] and any("-3.5" in e for e in out["validation"]["first_attempt_errors"])
