<<<<<<< HEAD
# Macro Event Impact Retriever

RAG pipeline that grounds LLM answers about market reactions in retrieved historical
macro events (CPI releases, FOMC decisions) and their measured market moves.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then add your keys
python check_env.py
```

## Layout
- `src/ingest/`     pull FRED + market data
- `src/features/`   event table + reaction metrics (event study)
- `src/retrieval/`  embeddings, index, hybrid retrieval
- `src/generation/` grounded prompt, LLM call, validation
- `src/api/`        FastAPI service
- `app/`            Streamlit UI
- `eval/`           test queries + evaluation scripts
=======
# macro-event-retriever
>>>>>>> 8c6c2a3087c2ade125e0dfb5cafc5af223452177
