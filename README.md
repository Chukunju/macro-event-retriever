# Macro Event Impact Retriever

Ask how US markets reacted to past inflation (CPI) reports and Federal Reserve rate changes. Summaries are written from retrieved, dated records, and an automatic check tests every cited event and number. An answer that still fails after one retry is shown with a red **NOT VERIFIED** banner.

> Describes what happened after past events. It is not a forecast and not investment advice.

```mermaid
flowchart TB
    subgraph build["Build once"]
        direction LR
        A["FRED / ALFRED<br/>CPI first releases, Fed target"] --> C["Event table<br/>surprise, Fed stance, reactions"]
        B["Yahoo Finance<br/>SPY, 10y yield, DXY, GLD"] --> C
        C --> D["Documents<br/>situation text + metadata"]
        D --> E[("Chroma index<br/>MiniLM embeddings")]
    end
    subgraph ask["Every question"]
        direction LR
        Q["Question"] --> P["Rule-based parser<br/>filters + numeric targets"]
        P --> R["Hybrid retrieval<br/>filter, cosine, numeric closeness"]
        R --> L["Gemini<br/>JSON answer from records"]
        L --> V{"Validator"}
        V -- "fails: one retry" --> L
        V --> U["Streamlit / FastAPI<br/>verified or NOT VERIFIED"]
    end
    build --> ask
```

<!-- Add app screenshots here once captured:
![Answer view](docs/screenshots/answer.png)
![Event-study chart](docs/screenshots/explore.png)
-->

## What it does

Pick a situation or type one, for example *"CPI came in hot while the Fed was hiking"*. The app:

1. finds the matching historical events,
2. shows how the S&P 500 (SPY), 10-year Treasury yield, US dollar index and gold (GLD) moved on the day and over 5 and 20 trading days,
3. optionally writes a short, cited summary with Gemini,
4. checks that summary in code.

It also provides an event-study chart (median path and middle-half band), an event timeline, a distribution of moves, a downloadable colour-graded table, a colour-blind-friendly palette, and an instant mode that uses no language model.

**Dataset** (build of November 2026): 396 events from January 2000, made up of 321 CPI releases and 75 Fed rate-change days. The data is not committed; the pipeline below downloads and rebuilds it, so counts grow as new events are published.

## Quick start

Requires Python 3.10+.

```bash
git clone https://github.com/Chukunju/macro-event-retriever.git
cd macro-event-retriever
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env               # Windows: Copy-Item .env.example .env
python check_env.py                # checks packages and keys
```

Add your keys to `.env`:

| Key | Used for |
|---|---|
| `FRED_API_KEY` ([free](https://fred.stlouisfed.org/docs/api/api_key.html)) | data download |
| `GEMINI_API_KEY` (Google AI Studio) | AI summaries only; instant mode does not need it |

Build the dataset and index (the first run downloads the embedding model, about 90 MB):

```bash
python run_ingest.py       # CPI releases, Fed funds target, market prices
python run_features.py     # event table with market reactions
python run_documents.py    # searchable text for each event
python run_index.py        # embeddings and Chroma index
```

Run:

```bash
streamlit run app/streamlit_app.py            # the app
uvicorn src.api.main:app --port 8000          # optional API, docs at /docs
```

API example (`GET /health` is also available):

```bash
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "Fed hiked rates by 75 basis points", "k": 5, "with_answer": false}'
```

Tests (195 test cases, written to run without API keys):

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

## How it works

### Events and measurements

- **CPI event:** the release date. *Hot* or *cold* means monthly CPI was more than 0.1 percentage point above or below the average of the previous six releases; otherwise *in line*. This stands in for analyst forecasts, which are not in the data.
- **Fed event:** a day the target rate changed. The stance (*hiking*, *cutting*, *steady*) at a CPI release comes from the change in the target over the previous six months (threshold 0.25 points).
- **Reaction:** the move from the close before the event to the close on the event day ("day 0"), and cumulatively through 5 and 20 trading days. Each day-0 move also has a z-score against the previous 60 trading days of volatility.

### Retrieval

- A rule-based parser turns the question into filters (event type, CPI surprise, Fed stance, hike or cut) and numeric preferences (basis points, annual or monthly inflation).
- Filters narrow the events in Chroma; cosine similarity and numeric closeness are then computed exactly over every match.
- If too few events match, the Fed-stance filter and then the surprise filter are relaxed, and the answer notes it.
- "The last time..." questions return the most recent matches.
- Summary statistics (S&P 500 and 10-year yield) are computed in code. They cover **all** matches for general questions, and only the **shown** events when the question asks for the most recent cases or includes a numeric target.

### Generation and validation

- The prompt supplies only the records, statistics and retrieval notes, and forbids outside knowledge, predictions and new arithmetic.
- The validator checks that every cited event was retrieved, every sentence with numbers has a citation, and every number appears in the supplied text (signed figures must match in sign).
- It does **not** check direction words, interpretation, or that a number is attached to the right event.

## Design decisions

- **No look-ahead in CPI.** Values come from ALFRED first releases, and the previous month is taken as known on the release day, so later revisions do not leak in.
- **Search the situation, not the outcome.** Only the description of the event is embedded. Market reactions are added afterwards, so precedents are not chosen by how markets moved.
- **Fed announcement dates.** FRED dates target changes by effective date, so changes after December 16, 2008 are shifted back one day.
- **Exact scoring.** Numeric closeness is applied to every filtered match, not to a text-similarity shortlist. At about 400 events this is cheap.

## Evaluation

The test sets are small and hand-written: treat these as sanity checks, not benchmarks. Cases and raw results are in [`eval/`](eval/).

### Retrieval against embeddings-only search (7 queries)

![Precision at 5 for embeddings-only search versus this system](docs/images/retrieval_precision.png)

| Metric | Embeddings only | Random events passing the filters | This system |
|---|---|---|---|
| Mean precision@5 | 0.63 | 1.00 \* | 1.00 \* |
| Mean error on a requested number \*\* | 18.55 | 13.50 | 1.30 |

\* Satisfies the filters by construction, so it is not evidence of quality on its own.
\*\* Averaged across five queries mixing basis points and inflation percentages, so use it only to compare columns. The embeddings-only mean covers four, as one query returned no comparable value.

### Query parser

| Set | Whole-query accuracy |
|---|---|
| Development, first round | 21/26 (81%) |
| Held-out, first round | 7/10 (70%) |
| Development, after fixes (tuned on this set) | 29/29 (100%) |
| Fresh held-out set | 8/10 (80%) |

Both remaining misses are vocabulary gaps ("beat forecasts", "weak CPI print"). The app shows an "Interpreted as" line so you can see what was understood.

### Embeddings alone (5 queries the parser cannot read)

Precision@10 relative to the base rate was 14.6x for "emergency easing during a crisis", 11.3x for "aggressive large tightening moves", and 0.0x for the three queries about inflation levels or trends. Metadata filters, not embeddings, do the work on inflation concepts.

### Answer faithfulness (12 questions, Gemini, November 2026)

- 10 of 12 (83%) passed validation on the first attempt.
- 12 of 12 passed after at most one retry (mean 1.17 attempts).
- All first-attempt failures were sentences with numbers but no citation.

### What the model remembers without records

The model was asked for day-0 S&P 500 moves with no data. It gave a figure for 11 of 12 events.

![Model's remembered day-0 moves compared with the dataset](docs/images/memory_baseline.png)

| Measure | Result |
|---|---|
| Mean absolute error | 0.35 points (always guessing 0% gives 1.38) |
| Within 0.25 points | 73% (8 of 11) |
| Correct direction | 82% |
| Mean error by stated confidence: high / medium / low | 0.05 / 0.68 / 1.43 (7 / 3 / 1 answers) |

It was close on many well-known days and off by 0.7 to 1.4 points on three older events. Ground truth is this project's own SPY-based dataset.

## Limitations

- Fed meetings where rates were held are not events.
- CPI "surprise" is relative to recent releases, not consensus forecasts.
- Results are descriptive: no significance tests, no control for other same-day news, and some subsets are small.
- A CPI release is dropped when the previous month's value is unavailable.
- SPY stands in for the S&P 500 index, so figures can differ slightly from index values.
- The retriever has no date filter (the app's year slider only filters the display).
- The Gemini free tier can be busy. The app retries, falls back to other models and caches validated answers for the session.

## Project structure

```
app/streamlit_app.py   user interface
src/ingest/            FRED and Yahoo Finance downloads
src/features/          reactions, event table, documents
src/retrieval/         embeddings, Chroma index, query parser, retriever
src/generation/        prompt, Gemini client, answer, validator
src/api/               FastAPI service and question builder
eval/                  test cases and results
tests/                 pytest suite
docs/                  README images and the script that draws the charts
run_*.py               pipeline, query and evaluation entry points
scripts/               one-off patch and diagnostic scripts (not needed to run the project)
```

**Stack:** Python, pandas, sentence-transformers (`all-MiniLM-L6-v2`), ChromaDB, Gemini API, FastAPI, Streamlit, Altair, pytest.

## Next steps

- Compare two situations side by side, and filter retrieval by date.
- Add scheduled FOMC dates so "Fed held rates" is retrievable.
- Use consensus forecasts for CPI surprise, and add bootstrap confidence intervals.
- Fall back to a language model when the parser finds no filter.
- Add CI and a Docker image.

## Data, credits and license

CPI release history and the Fed funds target come from FRED/ALFRED (Federal Reserve Bank of St. Louis). Market prices come from Yahoo Finance via `yfinance`; check its terms before redistributing raw prices. Developed with AI assistance (Claude).

Released under the [MIT License](LICENSE).


## Architecture

```mermaid
flowchart TD
    subgraph DATA["Data (built once)"]
        A["FRED / ALFRED CPI, Fed decisions, market prices"] --> B["396 event records<br/>text + metadata + market reactions"]
        B --> C["MiniLM embeddings"]
        C --> D[("Chroma")]
        C --> E[("PostgreSQL + pgvector<br/>parallel copy, same dense results")]
    end
    subgraph AGENT["Answering a question (LangGraph)"]
        Q["Question + thread memory (SQLite)"] --> M["Model node (Gemini)"]
        M -->|"tool call"| T["search_events / get_reaction_stats / compare_situations"]
        T --> R["Retriever: query parser, filters, dense similarity"]
        R --> D
        T -->|"statistics computed in code"| M
        M -->|"final JSON answer"| V["Validate: schema, per-event claims vs dataset, citations and numbers, count and scope checks"]
        V -->|"errors: retry once"| M
        V -->|"pass"| OK["VERIFIED answer"]
        V -->|"fail again"| NV["NOT VERIFIED answer"]
    end
    subgraph EVAL["Offline evaluation"]
        X["run_eval_ranking.py: dense, BM25, hybrid RRF, hybrid + cross-encoder"] --> D
    end
```

OpenTelemetry spans (optional) cover the turn, each graph node and each tool call. The retriever used by the agent ranks by parser filters plus dense similarity; hybrid search and the cross-encoder are evaluated offline and are not part of that path.

## What did not work (and what is still open)

- **Plain hybrid search did not beat dense.** Reciprocal rank fusion of BM25 and dense scored nDCG@10 0.41 against 0.45 (paired difference -0.03, 95% interval -0.12 to +0.06). BM25 alone was clearly worse (-0.14), although it won on literal phrasing: "inflation roughly in line with the recent trend" scored 1.00 against 0.08 for dense.
- **The cross-encoder helps on average, not everywhere.** +0.11 nDCG@10 (interval +0.04 to +0.20) but it won 22 queries, tied 11 and lost 14. On "inflation surprised to the upside while the central bank was raising rates" dense scored 0.40 and the cross-encoder 0.00.
- **The best-measured retriever is not the one the agent uses.** Hybrid + cross-encoder is evaluated offline only; wiring it into the live retriever and measuring the end-to-end effect is open work.
- **Retrieval cannot answer numeric-level questions.** "Inflation above six percent" and "near nine percent" score 0.00 for every system, because the event text does not state the year-over-year rate. The query parser handles such filters in the full pipeline.
- **Prompt changes did not fix citation slips.** Tightening the prompt moved the same 12 questions from 10 to 11 passes on the first attempt (noise-level) and the same question failed again. A deterministic fix (autocite, which attaches citations only when every number is grounded) did, and it fired on 3 of 8 fresh questions, so those answers would likely have failed without it.
- **The checks catch real errors rarely.** In 12 agent questions they fired twice (26 invented citations; a scope overstatement), both genuine. No wrong per-event claim has appeared in any live run, so the claim check is a guarantee, not a measured gain.
- **A 12/12 result was thrown away.** A run that looked perfect silently mixed three models through the app's fallback chain, so benchmarks now pin one model with fallback disabled.
- **Verified does not mean relevant.** An answer to "Fed held rates steady" correctly said the records cannot answer it, then added statistics over all rate decisions. Early on, "rate cuts in 2008" reported statistics for every cut since 2000 as if they were 2008; the tool layer now restricts statistics to years named in the question, but the retriever itself has no date filter.
- **Samples are small** (12 + 8 + 8 questions, 47 rule-graded ranking queries) and the free-tier API returned intermittent 503/504 errors.

## Milestone 2: retrieval evaluation and claim-level verification

### Ranking evaluation (47 queries over 396 events)
Graded relevance comes from event metadata (surprise label, Fed stance, size, year, inflation level), not from the text the retrievers search. 12 queries were written first and 41 more afterwards; 6 of those 41 were removed because their rules matched too few or too many events, leaving 47. Phrasings are deliberately paraphrased. Reproduce with `python run_eval_ranking.py --rerank`.

| System | Precision@5 | Recall@20 | MRR | nDCG@10 |
|---|---|---|---|---|
| Dense (MiniLM) | 0.28 | 0.42 | 0.45 | 0.45 |
| BM25 | 0.20 | 0.36 | 0.27 | 0.30 |
| Hybrid (RRF) | 0.29 | 0.42 | 0.38 | 0.41 |
| Hybrid + cross-encoder | 0.40 | 0.46 | 0.57 | 0.56 |

Against dense, the paired nDCG@10 difference is +0.11 for hybrid + cross-encoder (95% bootstrap interval +0.04 to +0.20, leave-one-out range +0.09 to +0.13); it wins on 22 queries, ties on 11 and loses on 14, so the gain is an average, not a uniform improvement. BM25 is worse (-0.14, interval -0.27 to -0.02) and plain hybrid is indistinguishable from dense (-0.03, interval -0.12 to +0.06): the cross-encoder, not the fusion, produces the gain. BM25 wins on literal phrasing such as "in line with the recent trend". Queries about numeric levels ("inflation above six percent") score 0.00 for every system because the event text does not state that figure; the full system handles them through the query parser.

### Claim-level verification
Every number the model states for one event is a claim (event, metric, window, value) validated with a Pydantic schema and checked against the dataset, so a real number attached to the wrong event is rejected (covered by unit tests). Optional autocite appends the retrieved event IDs to a sentence with no citation, only when all of its numbers appear in the supplied records, and records that it did. A count check rejects phrases such as "all 5 matching events" when retrieval reported a different total.

All runs use `gemini-3.5-flash-lite` with model fallback disabled (`--pin`).

| Setup | Questions | First attempt | After one retry |
|---|---|---|---|
| Prompt v1 | 12 | 10 | 11 |
| Prompt v2 | 12 | 11 | 11 |
| Prompt v2 + autocite | 12 | 12 | 12 |
| + count check | 12 | 11 | 12 |
| + count check, held-out questions | 8 | 8 | 8 |

Notes: the 12 questions were used to develop the prompt and autocite rule, so those rows are upper bounds; the 8 held-out questions were written afterwards and not tuned on. No wrong claim appeared in any live run, so the claim check has never fired on real output; it is a guarantee, not a measured gain. The count check fired once in 20 questions. Samples are small, and model output varies between runs.

### Known gaps
- Claims cover only numbers the model declares; the original validator is the backstop for the rest.
- The count check recognises only phrases using "matching", "total" or "in the database".
- Rule-graded relevance can favour lexical search on easy phrasings.
- The free-tier Gemini API returns intermittent 503 errors; fallback models are disabled in benchmarks and enabled in the app.

## Milestone 3: tool-calling agent

The model chooses among three tools: `search_events` (total matching events, example records, statistics), `get_reaction_stats` (statistics for listed event ids) and `compare_situations` (two situations plus the difference of medians). All numbers come from code, not from the model. Statistics cover all matching events unless the question asks for the latest events or a numeric target, in which case they cover only the events shown; every tool result states which (`stats_scope`), and the answer is checked against it.

The final answer is validated before it is shown: a Pydantic schema, each per-event claim against the dataset, citations and number grounding against the tool results, a check that stated totals match the retrieval count, and a check against calling shown-only statistics "all matching events". One retry feeds the errors back; an answer that still fails is shown as NOT VERIFIED. Optional autocite adds the retrieved event ids to a sentence whose numbers are all grounded but which has no citation, and records that it did.

All runs use `gemini-3.5-flash-lite` with model fallback disabled.

| Setup | Questions | First attempt | After one retry |
|---|---|---|---|
| Agent as first built | 12 original | 10 | 12 |
| Agent as first built | 8 held-out | 4 | 6 |
| Agent + autocite | 12 original | 12 | 12 |
| Agent + autocite (added after seeing these failures) | 8 held-out | 6 | 8 |
| Agent + autocite | 8 fresh held-out, run once | 8 | 8 |

Notes:
- In the first run both retried answers were real errors caught by the checks: one cited 26 events that no tool had returned, one called shown-only statistics "across all matching events". Autocite cannot fix either, so the improvement from 10 to 12 on the original questions is partly run-to-run variation.
- The fresh held-out set was written after the prompt and autocite were frozen and run once. No retry was needed, but autocite attached citations to 3 of the 8 answers, so without it those answers would probably have failed the citation check on the first attempt. One of the eight (the 2008 question) passed the checks but gave a misleading scope, see the next point.
- The retriever has no date filter. For "rate cuts in 2008" the 34 "matching events" are all Fed rate cuts since 2000, not only 2008, yet the answer presented the statistics as describing 2008. The checks verify numbers against tool output, not that the time period matches the question. Fixed afterwards in the tool layer: when the query names a year or a range of years, statistics cover only matching events from those years (the 2008 question now reports 7 events). The retriever itself still has no date filter, so the example events can come from other years, and phrases such as "during the financial crisis" are not mapped to years. This fix was added after the evaluation, so the tables above do not include it.
- The earlier claims-only path (no tools) passed 8 of 8 on the first held-out set, with autocite on.
- Verified means grounded, not relevant: an answer can correctly say the records cannot answer "Fed held rates steady" and still add statistics over all FOMC events.
- Absence statements ("the database contains 0 events ...") are not verified, because the number check allows bare numbers. Medians and differences are grounded in the tool output but not checked per metric.
- Samples are small. The free-tier Gemini API returned intermittent 503/504 errors; runs were resumed and fallback was disabled.

## LangGraph workflow and conversational memory

The tool-calling loop is also available as a LangGraph graph (`src/generation/agent_graph.py`) with nodes `start`, `model`, `tools`, `validate` and `retry`. It reuses the same tools and checks as the plain loop, and tests run both on the same scripted conversations and require identical verdicts, attempts, errors and tool calls. That covers four scripted scenarios, not the evaluation question sets, so the evaluation numbers above describe the plain loop.

Memory is per conversation thread, stored by a SQLite checkpointer (`memory/agent_memory.sqlite`, not committed). The last three verified answers are given to the model as context, and the events they cite are reloaded so claims about them can still be checked; answers that failed verification are stored but never reused. Try it with `python run_chat.py --thread demo`: a follow-up such as "now compare that to cold CPI" refers to the earlier answer, and the memory survives a restart (checked by hand in one conversation, and by a test).

Limits: earlier answers are treated as grounded text because they were verified, so a follow-up can repeat a number from them; the model's raw turns are not saved, so a turn cannot be resumed halfway; the rule that every answer must call a tool also fires on pure memory questions, which re-runs a search needlessly.

## Observability (OpenTelemetry)

The LangGraph agent can emit OpenTelemetry spans: one `agent.ask` span per turn (verified, attempts, tool calls, claims, error count), one span per graph node (`agent.model`, `agent.tools`, `agent.validate`, `agent.retry`) and one `agent.tool_call` span per tool call. Tracing is off by default and costs nothing when off; `python run_chat.py --trace` writes spans to `traces/spans.jsonl`, and `python scripts/summarize_traces.py` prints a latency table. An OTLP exporter is wired in (set `OTEL_EXPORTER_OTLP_ENDPOINT` and install the OTLP exporter) but has not been tested here.

`python run_trace_eval.py` runs the 12 original questions through the traced graph. One run with `gemini-3.5-flash-lite` on the free tier: 12 of 12 verified, 11 on the first attempt (no autocite); a turn took 13.2 s at the median (46.2 s maximum), a model call 6.8 s (40.0 s maximum), a tool call 29 ms and validation 2 ms. The checks add well under 1% to latency; the time is spent waiting for the model. This is a single run on a variable free tier, not a benchmark. Only the LangGraph agent is traced, and token counts are not recorded.

### Optional cross-encoder reranking in the live retriever

The offline benchmark above uses hybrid search plus a cross-encoder, but the live retriever applies the query parser's filters and then ranks by dense similarity. I added an optional step to the live path (`retrieve(..., reranker=..., pool=30)`, or `AGENT_RERANK=1` for the agent). It reorders the top 30 candidates with the cross-encoder. It is skipped for queries with a numeric target and for "latest" queries, and the statistics set is unchanged.

On the same 47 queries (10 events returned), nDCG@10 went from 0.600 to 0.655. The paired difference is +0.055 (95% bootstrap interval +0.007 to +0.106), with 22 wins, 16 ties and 9 losses. The lower end of the interval is close to zero, a few queries gained a lot while a few got worse, and the configuration is dense plus cross-encoder, not hybrid. The queries were also used while developing the parser and are graded by metadata rules, so I treat this as a modest, preliminary gain. The reranker is off by default, and its effect on answer faithfulness has not been measured. Full per-query results are in `eval/results_rerank_live.md`.

### Synthetic scaling benchmark (PostgreSQL + pgvector)

The real corpus has 396 events, so every index type is instant on it. To see how the index types scale, `run_pg_bench.py` loads 100,000 synthetic vectors (384 dimensions, 200 Gaussian clusters) into a throwaway table and runs 200 top-10 cosine queries. Recall@10 is measured against the exact scan. This is **synthetic data, one local Docker Postgres, one run**, so it shows relative behaviour only.

| Method | Setting | Median ms | p95 ms | Recall@10 | Index build s |
|---|---|---|---|---|---|
| Exact scan (no index) | - | 36.6 | 41.8 | 1.000 | - |
| IVFFlat (lists=316) | probes=1 | 1.3 | 2.0 | 0.876 | 2.9 |
| IVFFlat (lists=316) | probes=10 | 2.6 | 3.9 | 1.000 | 2.9 |
| IVFFlat (lists=316) | probes=30 | 5.7 | 7.5 | 1.000 | 2.9 |
| HNSW (m=16, ef_construction=64) | ef_search=10 | 2.2 | 4.0 | 0.803 | 36.7 |
| HNSW (m=16, ef_construction=64) | ef_search=40 | 2.9 | 4.0 | 0.959 | 36.7 |
| HNSW (m=16, ef_construction=64) | ef_search=100 | 3.0 | 4.4 | 0.986 | 36.7 |

Both indexes cut median latency from about 37 ms to about 3 ms (roughly 13x) while keeping recall@10 above 0.95, and recall trades against latency through `probes` and `ef_search`. IVFFlat matched or beat HNSW here and built about 12x faster, but the clustered synthetic data suits IVFFlat's partitioning, so this should not be read as IVFFlat being better on real embeddings. The app itself still searches through Chroma.
