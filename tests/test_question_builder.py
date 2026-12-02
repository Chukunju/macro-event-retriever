import itertools

from src.api.question_builder import build_question
from src.retrieval.query_parser import parse_query


def test_every_cpi_choice_is_read_back_correctly():
    for surprise, regime, yoy, recent in itertools.product(
            [None, "hot", "cold", "inline"], [None, "hiking", "cutting", "steady"], [None, 9.0], [False, True]):
        q = build_question("CPI", surprise=surprise, regime=regime, inflation=yoy, recent=recent)
        p = parse_query(q)
        assert (p.event_type, p.surprise_label, p.fed_regime, p.target_yoy, p.recent) == \
            ("CPI", surprise, regime, yoy, recent), q


def test_every_fed_choice_is_read_back_correctly():
    for direction, size, yoy, recent in itertools.product(
            [None, "hike", "cut"], [None, 25, 50, 75], [None, 3.0], [False, True]):
        q = build_question("FOMC", direction=direction, size_bp=size, inflation=yoy, recent=recent)
        p = parse_query(q)
        want_bp = float(size) if size else None
        assert (p.event_type, p.direction, p.target_bp, p.target_yoy, p.recent) == \
            ("FOMC", direction, want_bp, yoy, recent), q
