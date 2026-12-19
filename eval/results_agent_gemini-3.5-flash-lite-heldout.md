# Tool-calling agent faithfulness (gemini-3.5-flash-lite-heldout)

8 of 8 questions completed. One model, no fallback. Every answer is checked against what the tools returned.

| Measure | Result |
|---|---|
| Passed on first attempt | 4 of 8 |
| Passed after at most one retry | 6 of 8 |
| Mean attempts | 1.50 |
| Mean tool calls per question | 1.4 |
| Tool calls that returned an error | 0 |
| Claims made (total) | 48 |

Questions where a check failed on the first attempt:

- schema: 0
- claims: 0
- base: 3
- counts: 1
- no_tool: 0

Remaining failures:

- a sentence with numbers has no citation (1)
- "0 matching events" says 0, but the retrieval results list 41 matching (1)

| Question | Verified | Attempts | Tools called |
|---|---|---|---|
| How did gold react when CPI came in hot? | NO | 2 | search_events |
| What happened to the US dollar after the Fed cut rates by 25 basis points? | yes | 1 | search_events |
| How did the 10-year Treasury yield react to a cold CPI print while the Fed was hiking? | yes | 2 | search_events |
| What happened when the Fed hiked rates by 100 basis points? | NO | 2 | search_events |
| What happened when the Fed held rates steady at a meeting? | yes | 1 | search_events, search_events, search_events |
| How did markets react to CPI with monthly inflation around 0.1%? | yes | 1 | search_events |
| How did markets react to an emergency Fed rate cut during a financial crisis? | yes | 2 | search_events, get_reaction_stats |
| How did stocks react to hot CPI prints compared with cold CPI prints? | yes | 1 | compare_situations |
