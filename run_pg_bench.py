"""Synthetic latency benchmark: exact vs IVFFlat vs HNSW on 100k vectors in Postgres.

The vectors are synthetic (clustered Gaussians, 384 dims), NOT real embeddings.
Numbers show how the index types behave at this scale on this machine only.
"""
import argparse, statistics, time
import numpy as np
import psycopg
from pgvector.psycopg import register_vector

DSN = "postgresql://macro:macro@localhost:5433/macro"
DIM = 384
K = 10


def make_data(n, nq, seed=0, clusters=200, noise=0.5):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((clusters, DIM)).astype(np.float32)

    def draw(m):
        a = rng.integers(0, clusters, m)
        x = centers[a] + noise * rng.standard_normal((m, DIM)).astype(np.float32)
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    return draw(n), draw(nq)


def load(conn, X):
    conn.execute("DROP TABLE IF EXISTS bench_vec")
    conn.execute(f"CREATE UNLOGGED TABLE bench_vec (id int PRIMARY KEY, emb vector({DIM}))")
    t = time.perf_counter()
    with conn.cursor() as cur:
        with cur.copy("COPY bench_vec (id, emb) FROM STDIN WITH (FORMAT BINARY)") as cp:
            cp.set_types(["int4", "vector"])
            for i, v in enumerate(X):
                cp.write_row((i, v))
    conn.execute("ANALYZE bench_vec")
    return time.perf_counter() - t


def run_queries(conn, Q):
    sql = f"SELECT id FROM bench_vec ORDER BY emb <=> %s LIMIT {K}"
    for q in Q[:10]:
        conn.execute(sql, (q,)).fetchall()
    times, results = [], []
    for q in Q:
        t = time.perf_counter()
        rows = conn.execute(sql, (q,)).fetchall()
        times.append((time.perf_counter() - t) * 1000)
        results.append([r[0] for r in rows])
    return times, results


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def recall(truth, got):
    return statistics.mean(len(set(a) & set(b)) / K for a, b in zip(truth, got))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--queries", type=int, default=200)
    a = ap.parse_args()

    X, Q = make_data(a.n, a.queries)
    conn = psycopg.connect(DSN, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    conn.execute("SET maintenance_work_mem = '512MB'")
    conn.execute("SET max_parallel_maintenance_workers = 0")

    print(f"loading {a.n} synthetic vectors ...")
    load_s = load(conn, X)
    rows = []

    print("exact (no index) ...")
    t, truth = run_queries(conn, Q)
    rows.append(("Exact scan (no index)", "-", statistics.median(t), pct(t, 95), 1.0, 0.0))

    lists = int(round(a.n ** 0.5))
    print(f"IVFFlat lists={lists} ...")
    t0 = time.perf_counter()
    conn.execute(f"CREATE INDEX bench_ivf ON bench_vec USING ivfflat (emb vector_cosine_ops) WITH (lists = {lists})")
    build = time.perf_counter() - t0
    for probes in (1, 10, 30):
        conn.execute(f"SET ivfflat.probes = {probes}")
        t, got = run_queries(conn, Q)
        rows.append((f"IVFFlat (lists={lists})", f"probes={probes}", statistics.median(t), pct(t, 95), recall(truth, got), build))
    conn.execute("DROP INDEX bench_ivf")

    print("HNSW m=16 ef_construction=64 ...")
    t0 = time.perf_counter()
    conn.execute("CREATE INDEX bench_hnsw ON bench_vec USING hnsw (emb vector_cosine_ops) WITH (m = 16, ef_construction = 64)")
    build = time.perf_counter() - t0
    for ef in (10, 40, 100):
        conn.execute(f"SET hnsw.ef_search = {ef}")
        t, got = run_queries(conn, Q)
        rows.append(("HNSW (m=16, ef_construction=64)", f"ef_search={ef}", statistics.median(t), pct(t, 95), recall(truth, got), build))

    conn.execute("DROP TABLE bench_vec")

    out = ["# Synthetic vector-search benchmark (PostgreSQL + pgvector)", "",
           f"{a.n} synthetic vectors ({DIM} dims, 200 Gaussian clusters, unit length), {a.queries} queries drawn from the same distribution, top-{K}, cosine distance.",
           "Recall@10 is measured against the exact scan. One local Docker Postgres, one connection, queries run sequentially, 10 warm-up queries.",
           f"Bulk load: {load_s:.1f} s.", "",
           "| Method | Setting | Median ms | p95 ms | Recall@10 | Index build s |", "|---|---|---|---|---|---|"]
    for m, s, med, p95, rc, b in rows:
        out.append(f"| {m} | {s} | {med:.1f} | {p95:.1f} | {rc:.3f} | {'-' if b == 0.0 else f'{b:.1f}'} |")
    out += ["", "Caveats: synthetic clustered data, not real embeddings, so recall on real data can differ. Timings depend on this machine and a single run. "
            "The real corpus has 396 events, where all of these methods are effectively instant; this only shows how the index types scale."]
    text = "\n".join(out) + "\n"
    open("eval/results_pg_bench.md", "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    main()