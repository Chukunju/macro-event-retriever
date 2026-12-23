"""PostgreSQL + pgvector store for the event corpus: dense (cosine) search with optional filters, and
full-text search. Note: Postgres ts_rank is not BM25; the BM25 ranking still comes from src/retrieval/bm25.py."""
import os
import re

import numpy as np

DEFAULT_URL = "postgresql://macro:macro@localhost:5433/macro"
DIM = 384


def connect(url=None):
    import psycopg
    from pgvector.psycopg import register_vector
    conn = psycopg.connect(url or os.environ.get("DATABASE_URL", DEFAULT_URL), autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def init_schema(conn, dim=DIM):
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS events (
            event_id   text PRIMARY KEY,
            event_type text,
            event_date date,
            year       int,
            text       text NOT NULL,
            meta       jsonb NOT NULL,
            embedding  vector({int(dim)}) NOT NULL,
            tsv        tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
        )""")
    conn.execute("CREATE INDEX IF NOT EXISTS events_embedding_hnsw ON events USING hnsw (embedding vector_cosine_ops)")
    conn.execute("CREATE INDEX IF NOT EXISTS events_tsv_gin ON events USING gin (tsv)")
    conn.execute("CREATE INDEX IF NOT EXISTS events_type_year ON events (event_type, year)")


def upsert(conn, rows):
    """rows: iterable of (event_id, text, meta dict, embedding). Safe to run repeatedly."""
    from psycopg.types.json import Jsonb
    n = 0
    with conn.cursor() as cur:
        for eid, text, meta, vec in rows:
            cur.execute(
                """INSERT INTO events (event_id, event_type, event_date, year, text, meta, embedding)
                   VALUES (%s, %s, %s::date, %s, %s, %s, %s)
                   ON CONFLICT (event_id) DO UPDATE SET
                     event_type = EXCLUDED.event_type, event_date = EXCLUDED.event_date, year = EXCLUDED.year,
                     text = EXCLUDED.text, meta = EXCLUDED.meta, embedding = EXCLUDED.embedding""",
                (eid, meta.get("event_type"), meta.get("event_date"), meta.get("year"), text,
                 Jsonb(meta), np.asarray(vec, dtype=np.float32)))
            n += 1
    return n


def load_from_chroma(conn, collection):
    got = collection.get(limit=100000, include=["documents", "metadatas", "embeddings"])
    ids, metas, embs = got["ids"], got["metadatas"], got["embeddings"]
    docs = got.get("documents")
    if docs is None:
        docs = [None] * len(ids)
    rows = [(eid, doc or meta.get("context_text", ""), meta, embs[i])
            for i, (eid, doc, meta) in enumerate(zip(ids, docs, metas))]
    return upsert(conn, rows)


def count(conn):
    return conn.execute("SELECT count(*) FROM events").fetchone()[0]


def search_dense(conn, qvec, k=10, event_type=None, year=None):
    """Nearest events by cosine similarity. Returns [(event_id, similarity)], best first."""
    qvec = np.asarray(qvec, dtype=np.float32)
    conds, params = [], [qvec]
    if event_type:
        conds.append("event_type = %s")
        params.append(event_type)
    if year:
        conds.append("year = %s")
        params.append(year)
    where = ("WHERE " + " AND ".join(conds)) if conds else ""
    params += [qvec, k]
    rows = conn.execute(
        f"SELECT event_id, 1 - (embedding <=> %s) FROM events {where} ORDER BY embedding <=> %s LIMIT %s",
        params).fetchall()
    return [(r[0], float(r[1])) for r in rows]


def search_text(conn, query, k=10):
    """Full-text search (any query word matches), ranked by ts_rank. Returns [(event_id, rank)]."""
    tokens = re.findall(r"[A-Za-z0-9]+", (query or "").lower())
    if not tokens:
        return []
    rows = conn.execute(
        "SELECT event_id, ts_rank(tsv, q) AS r FROM events, to_tsquery('english', %s) q "
        "WHERE tsv @@ q ORDER BY r DESC LIMIT %s", (" | ".join(tokens), k)).fetchall()
    return [(r[0], float(r[1])) for r in rows]