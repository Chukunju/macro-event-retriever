"""Copy the events (text, metadata, embeddings) from Chroma into Postgres + pgvector. Safe to rerun."""
from src import config
from src.retrieval import pg_store
from src.retrieval.index import get_collection

conn = pg_store.connect()
pg_store.init_schema(conn)
n = pg_store.load_from_chroma(conn, get_collection(config.CHROMA_DIR))
print(f"loaded {n} events; {pg_store.count(conn)} rows in Postgres")