# Answer faithfulness evaluation

Questions completed: **12/12**

- Passed validation on the first attempt: **10/12** (83%)
- Passed validation after at most one retry: **12/12** (100%)
- Mean attempts per question: **1.17**

What went wrong on first attempts (count of problems):

- sentence with numbers but no citation: 3

| Question | Filters | Matching events | Attempts | Result |
|---|---|---|---|---|
| How did markets react the last time CPI came in hot while the Fed was hiking? | event type CPI, CPI surprise hot, Fed regime hiking | 31 | 1 | validated |
| How did markets react when CPI came in cold while the Fed was cutting? | event type CPI, CPI surprise cold, Fed regime cutting | 21 | 2 | validated |
| What happened when the Fed hiked rates by 75 basis points? | event type FOMC, Fed move hike | 41 | 1 | validated |
| What happened when the Fed cut rates by 50 basis points? | event type FOMC, Fed move cut | 34 | 2 | validated |
| How did markets react when CPI came in hot with inflation around 9%? | event type CPI, CPI surprise hot | 118 | 1 | validated |
| Latest hot CPI report | event type CPI, CPI surprise hot | 118 | 1 | validated |
| What happened after the Fed raised rates by a quarter point? | event type FOMC, Fed move hike | 41 | 1 | validated |
| How did the S&P 500 react to cold CPI prints? | event type CPI, CPI surprise cold | 106 | 1 | validated |
| Fed cut rates when inflation was 3% | event type FOMC, Fed move cut | 34 | 1 | validated |
| How did markets react when CPI came in in line while the Fed was on hold? | event type CPI, CPI surprise inline, Fed regime steady | 41 | 1 | validated |
| The most recent time the Fed cut rates | event type FOMC, Fed move cut | 34 | 1 | validated |
| CPI came in hot with the Fed cutting rates | event type CPI, CPI surprise hot, Fed regime cutting | 33 | 1 | validated |

What validation does and does not show: it checks that cited events were retrieved, that every sentence with numbers is cited, and that every number appears in the records, statistics or notes with the same sign. It does not check direction words, interpretation, or whether the retrieved events were the right ones.
