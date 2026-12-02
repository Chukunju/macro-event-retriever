import chromadb
from chromadb.config import Settings

COLLECTION = "macro_events"


def get_client(path):
    return chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))


def get_collection(path):
    return get_client(path).get_collection(COLLECTION)


def build_index(docs: list, embedder, path, batch: int = 128):
    client = get_client(path)
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}})

    for i in range(0, len(docs), batch):
        chunk = docs[i:i + batch]
        vecs = embedder.encode([d["retrieval_text"] for d in chunk])
        metas = []
        for d in chunk:
            m = dict(d["metadata"])
            m["context_text"] = d["context_text"]
            metas.append(m)
        col.add(
            ids=[d["event_id"] for d in chunk],
            embeddings=vecs.tolist(),
            documents=[d["retrieval_text"] for d in chunk],
            metadatas=metas,
        )
    return col
