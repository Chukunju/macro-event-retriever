# Ranking evaluation

12 queries over 396 events, graded relevance (2 = fully relevant, 1 = partly). Precision, recall and MRR count only fully relevant events. These are free-text queries with no filters, so this tests the retrieval component on its own.

Random ordering would give precision@5 of about 0.07.

| System | Precision@5 | Recall@20 | MRR | nDCG@10 |
|---|---|---|---|---|
| Dense (MiniLM) | 0.23 | 0.25 | 0.43 | 0.34 |
| BM25 | 0.18 | 0.10 | 0.28 | 0.27 |
| Hybrid (RRF) | 0.22 | 0.21 | 0.31 | 0.34 |
| Hybrid + cross-encoder | 0.27 | 0.23 | 0.44 | 0.43 |

Difference in nDCG@10 against dense (paired over queries; 95% bootstrap interval; the last column is the mean when each single query is left out in turn):

| System | Mean difference | 95% interval | Wins / ties / losses | Leave-one-out range |
|---|---|---|---|---|
| BM25 | -0.07 | -0.31 to +0.18 | 4 / 0 / 8 | -0.16 to -0.00 |
| Hybrid (RRF) | -0.00 | -0.20 to +0.20 | 4 / 1 / 7 | -0.08 to +0.07 |
| Hybrid + cross-encoder | +0.09 | -0.05 to +0.27 | 5 / 2 / 5 | +0.01 to +0.12 |

nDCG@10 per query:

| Query | Relevant events | Dense (MiniLM) | BM25 | Hybrid (RRF) | Hybrid + cross-encoder |
|---|---|---|---|---|---|
| emergency rate cuts in a crisis | 19 | 0.77 | 0.00 | 0.00 | 0.60 |
| aggressive large tightening moves | 7 | 0.52 | 0.17 | 0.52 | 0.66 |
| small quarter point rate increases | 34 | 1.00 | 0.40 | 0.94 | 1.00 |
| the Fed raised rates while inflation was very high | 9 | 0.00 | 0.35 | 0.29 | 0.35 |
| the Fed cut rates while inflation was low | 11 | 0.52 | 0.33 | 0.39 | 0.48 |
| periods of runaway inflation while the central bank was tightening | 12 | 0.02 | 0.00 | 0.00 | 0.03 |
| deflation scare with very low inflation | 33 | 0.00 | 0.24 | 0.02 | 0.00 |
| inflation cooling as the central bank lowers rates | 21 | 0.31 | 0.12 | 0.07 | 0.22 |
| inflation reports that surprised to the upside while rates were rising | 31 | 0.33 | 0.00 | 0.26 | 0.21 |
| soft inflation data when the Fed was standing still | 46 | 0.28 | 0.69 | 0.62 | 0.57 |
| high inflation while the Fed held rates steady | 11 | 0.29 | 0.00 | 0.07 | 0.06 |
| inflation roughly in line with the recent trend | 91 | 0.08 | 1.00 | 0.94 | 1.00 |
