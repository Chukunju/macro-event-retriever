# Tool-calling agent faithfulness (gemini-3.5-flash-lite-heldout-autocite)

8 of 8 questions completed. One model, no fallback. Every answer is checked against what the tools returned.

| Measure | Result |
|---|---|
| Passed on first attempt | 6 of 8 |
| Passed after at most one retry | 8 of 8 |
| Mean attempts | 1.25 |
| Mean tool calls per question | 1.2 |
| Tool calls that returned an error | 0 |
| Claims made (total) | 47 |

Questions where a check failed on the first attempt:

- schema: 0
- claims: 0
- base: 1
- counts: 1
- no_tool: 0

| Question | Verified | Attempts | Tools called |
|---|---|---|---|
| How did gold react when CPI came in hot? | yes | 2 | search_events |
| What happened to the US dollar after the Fed cut rates by 25 basis points? | yes | 1 | search_events |
| How did the 10-year Treasury yield react to a cold CPI print while the Fed was hiking? | yes | 1 | search_events |
| What happened when the Fed hiked rates by 100 basis points? | yes | 1 | search_events |
| What happened when the Fed held rates steady at a meeting? | yes | 1 | search_events, search_events |
| How did markets react to CPI with monthly inflation around 0.1%? | yes | 1 | search_events |
| How did markets react to an emergency Fed rate cut during a financial crisis? | yes | 1 | search_events, get_reaction_stats |
| How did stocks react to hot CPI prints compared with cold CPI prints? | yes | 2 | compare_situations |
