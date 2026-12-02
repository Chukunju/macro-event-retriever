# Retrieval evaluation

## 1. Query parser accuracy

**Development set (used while building the parser):** whole-query accuracy **21/26** (81%)

Per field: event_type 100%, surprise_label 96%, fed_regime 96%, direction 100%, target_bp 100%, target_yoy 88%, target_mom 96%, recent 100%

Misparsed (expected -> got):

- "CPI surprised to the upside while the Fed was hiking": surprise_label: hot -> None
- "Fed cut rates when inflation was 3%": target_yoy: 3.0 -> None
- "Markets when inflation data came in cooler than expected and rates were being cut": fed_regime: cutting -> None
- "CPI came in at 0.5% monthly": target_yoy: None -> 0.5
- "Monthly CPI of 0.5%": target_yoy: None -> 0.5; target_mom: 0.5 -> None

**Held-out set (never used to tune the parser):** whole-query accuracy **7/10** (70%)

Per field: event_type 90%, surprise_label 70%, fed_regime 90%, direction 90%, target_bp 100%, target_yoy 100%, target_mom 100%, recent 100%

Misparsed (expected -> got):

- "Stocks after an unexpectedly high CPI reading": surprise_label: hot -> None
- "CPI beat expectations in a rate-hiking cycle": surprise_label: hot -> None
- "How did markets react when inflation cooled and the Fed was cutting rates?": event_type: CPI -> FOMC; surprise_label: cold -> None; fed_regime: cutting -> None; direction: None -> cut

## 2. Retrieval: naive semantic search vs filters vs the full system

A = embeddings only, no filters (naive RAG). B = random events that satisfy the filters. C = this system. Precision@5 = share of the 5 results that satisfy the question's criteria (B and C satisfy the filters by construction, so the informative comparison is A against them, plus the numeric error). Numeric error = mean distance between the requested number and the results' value (lower is better).

| Question | Prec@5 A | Prec@5 B/C | Numeric error A | B | C |
|---|---|---|---|---|---|
| CPI came in hot while the Fed was hiking | 0.80 | 1.00 | - | - | - |
| CPI came in cold while the Fed was cutting | 0.00 | 1.00 | - | - | - |
| Fed cut rates by 50 basis points | 1.00 | 1.00 | 10.00 | 14.38 | 0.00 (size in bp) |
| Fed hiked rates by 75 basis points | 1.00 | 1.00 | 50.00 | 43.20 | 5.00 (size in bp) |
| CPI came in hot with inflation around 9% | 1.00 | 1.00 | 9.46 | 6.31 | 0.78 (annual inflation %) |
| CPI came in cold with inflation around 2% | 0.60 | 1.00 | 4.73 | 1.39 | 0.04 (annual inflation %) |
| Fed raised rates when inflation was above 5% | 0.00 | 1.00 | nan | 2.21 | 0.68 (annual inflation %) |

Mean precision@5 of naive search (A): **0.63**. Mean numeric error: A 18.55, B 13.50, C 1.30.

## 3. Can embeddings alone understand queries the parser cannot read?

Precision@10 of pure embedding search against the base rate (the share of all events that satisfy the criteria). Lift above 1.0 means the embeddings help; around 1.0 means no better than picking events at random.

| Query | Precision@10 | Base rate | Lift |
|---|---|---|---|
| periods of runaway inflation while the central bank was tightening | 0.00 | 0.03 | 0.0x |
| deflation scare with very low inflation | 0.00 | 0.08 | 0.0x |
| emergency easing during a crisis | 0.70 | 0.05 | 14.6x |
| aggressive large tightening moves | 0.20 | 0.02 | 11.3x |
| inflation cooling as the central bank lowers rates | 0.00 | 0.05 | 0.0x |

Mean lift: **5.2x**.
