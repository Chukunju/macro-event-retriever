# Tool-calling agent faithfulness (gemini-3.5-flash-lite-heldout2-autocite)

8 of 8 questions completed. One model, no fallback. Every answer is checked against what the tools returned.

| Measure | Result |
|---|---|
| Passed on first attempt | 8 of 8 |
| Passed after at most one retry | 8 of 8 |
| Mean attempts | 1.00 |
| Mean tool calls per question | 1.0 |
| Tool calls that returned an error | 0 |
| Claims made (total) | 70 |

Questions where a check failed on the first attempt:

- schema: 0
- claims: 0
- base: 0
- counts: 0
- no_tool: 0

| Question | Verified | Attempts | Tools called |
|---|---|---|---|
| How did the dollar react to hot CPI while the Fed was hiking? | yes | 1 | search_events |
| What happened to the S&P 500 after the Fed's rate cuts in 2008? | yes | 1 | search_events |
| How did gold and the dollar compare after Fed rate hikes versus rate cuts? | yes | 1 | compare_situations |
| How did markets react to cold CPI when the Fed was on hold? | yes | 1 | search_events |
| What happened the last time the Fed hiked rates by 50 basis points? | yes | 1 | search_events |
| How did the 10-year yield react to quarter point Fed rate hikes? | yes | 1 | search_events |
| How did stocks react to CPI with annual inflation above 8%? | yes | 1 | search_events |
| Did the S&P 500 usually rise or fall on the day of a Fed rate cut? | yes | 1 | search_events |
