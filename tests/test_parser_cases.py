import pytest

from eval.cases import PARSER_CASES
from src.retrieval.query_parser import parse_query

DEFAULTS = dict(event_type=None, surprise_label=None, fed_regime=None, direction=None,
                target_bp=None, target_yoy=None, target_mom=None, recent=False)


@pytest.mark.parametrize("text,expected", PARSER_CASES)
def test_dev_case_still_parses(text, expected):
    got = parse_query(text)
    want = {**DEFAULTS, **expected}
    assert {k: getattr(got, k) for k in DEFAULTS} == want
