import os

import numpy as np
import pytest

pytest.importorskip("psycopg")
pytest.importorskip("pgvector")
from src.retrieval import pg_store

ROWS = [
    ("CPI-2000-01-14", "CPI inflation report came in hot", {"event_type": "CPI", "event_date": "2000-01-14", "year": 2000}, [1, 0, 0]),
    ("FOMC-2000-02-02", "Fed rate hike announced", {"event_type": "FOMC", "event_date": "2000-02-02", "year": 2000}, [0, 1, 0]),
    ("FOMC-2008-10-08", "Fed emergency rate cut during the crisis", {"event_type": "FOMC", "event_date": "2008-10-08", "year": 2008}, [0.1, 0.9, 0.1]),
]


@pytest.fixture(scope="module")
def conn():
    try:
        c = pg_store.connect(os.environ.get("TEST_DATABASE_URL"))
    except Exception as e:
        pytest.skip(f"no Postgres reachable ({type(e).__name__})")
    c.execute("DROP SCHEMA IF EXISTS pgtest CASCADE")
    c.execute("CREATE SCHEMA pgtest")
    c.execute("SET search_path TO pgtest, public")
    pg_store.init_schema(c, dim=3)
    pg_store.upsert(c, ROWS)
    yield c
    c.execute("DROP SCHEMA pgtest CASCADE")
    c.close()


def test_nearest_neighbour_order(conn):
    ids = [i for i, _ in pg_store.search_dense(conn, np.array([0, 1, 0]), k=3)]
    assert ids[0] == "FOMC-2000-02-02" and ids[1] == "FOMC-2008-10-08"


def test_filters_by_type_and_year(conn):
    got = pg_store.search_dense(conn, np.array([0, 1, 0]), k=5, event_type="FOMC", year=2008)
    assert [i for i, _ in got] == ["FOMC-2008-10-08"]


def test_full_text_search(conn):
    assert pg_store.search_text(conn, "emergency cut")[0][0] == "FOMC-2008-10-08"


def test_upsert_is_idempotent(conn):
    pg_store.upsert(conn, ROWS)
    assert pg_store.count(conn) == 3