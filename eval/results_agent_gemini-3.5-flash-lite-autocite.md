# Tool-calling agent faithfulness (gemini-3.5-flash-lite-autocite)

12 of 12 questions completed. One model, no fallback. Every answer is checked against what the tools returned.

| Measure | Result |
|---|---|
| Passed on first attempt | 12 of 12 |
| Passed after at most one retry | 12 of 12 |
| Mean attempts | 1.00 |
| Mean tool calls per question | 1.2 |
| Tool calls that returned an error | 0 |
| Claims made (total) | 115 |

Questions where a check failed on the first attempt:

- schema: 0
- claims: 0
- base: 0
- counts: 0
- no_tool: 0

| Question | Verified | Attempts | Tools called |
|---|---|---|---|
| How did markets react the last time CPI came in hot while the Fed was hiking? | yes | 1 | search_events |
| How did markets react when CPI came in cold while the Fed was cutting? | yes | 1 | search_events, get_reaction_stats |
| What happened when the Fed hiked rates by 75 basis points? | yes | 1 | search_events, get_reaction_stats |
| What happened when the Fed cut rates by 50 basis points? | yes | 1 | search_events, get_reaction_stats |
| How did markets react when CPI came in hot with inflation around 9%? | yes | 1 | search_events |
| Latest hot CPI report | yes | 1 | search_events |
| What happened after the Fed raised rates by a quarter point? | yes | 1 | search_events |
| How did the S&P 500 react to cold CPI prints? | yes | 1 | search_events |
| Fed cut rates when inflation was 3% | yes | 1 | search_events |
| How did markets react when CPI came in in line while the Fed was on hold? | yes | 1 | search_events |
| The most recent time the Fed cut rates | yes | 1 | search_events |
| CPI came in hot with the Fed cutting rates | yes | 1 | search_events |
