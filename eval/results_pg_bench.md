# Synthetic vector-search benchmark (PostgreSQL + pgvector)

100000 synthetic vectors (384 dims, 200 Gaussian clusters, unit length), 200 queries drawn from the same distribution, top-10, cosine distance.
Recall@10 is measured against the exact scan. One local Docker Postgres, one connection, queries run sequentially, 10 warm-up queries.
Bulk load: 1.4 s.

| Method | Setting | Median ms | p95 ms | Recall@10 | Index build s |
|---|---|---|---|---|---|
| Exact scan (no index) | - | 36.6 | 41.8 | 1.000 | - |
| IVFFlat (lists=316) | probes=1 | 1.3 | 2.0 | 0.876 | 2.9 |
| IVFFlat (lists=316) | probes=10 | 2.6 | 3.9 | 1.000 | 2.9 |
| IVFFlat (lists=316) | probes=30 | 5.7 | 7.5 | 1.000 | 2.9 |
| HNSW (m=16, ef_construction=64) | ef_search=10 | 2.2 | 4.0 | 0.803 | 36.7 |
| HNSW (m=16, ef_construction=64) | ef_search=40 | 2.9 | 4.0 | 0.959 | 36.7 |
| HNSW (m=16, ef_construction=64) | ef_search=100 | 3.0 | 4.4 | 0.986 | 36.7 |

Caveats: synthetic clustered data, not real embeddings, so recall on real data can differ. Timings depend on this machine and a single run. The real corpus has 396 events, where all of these methods are effectively instant; this only shows how the index types scale.
