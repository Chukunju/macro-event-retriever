from dataclasses import dataclass

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src import config
from src.api import service

app = FastAPI(title="Macro Event Impact Retriever",
              description="Grounded answers about market reactions to CPI releases and Fed rate changes.")


@dataclass
class Resources:
    col: object
    emb: object
    llm: object = None
    prices: object = None


_resources = None


def get_resources() -> Resources:
    global _resources
    if _resources is None:
        from src.retrieval.embedder import SentenceEmbedder
        from src.retrieval.index import get_collection
        _resources = Resources(get_collection(config.CHROMA_DIR), SentenceEmbedder(), None, service.load_prices())
    return _resources


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    k: int = Field(5, ge=1, le=10)
    with_answer: bool = True


@app.get("/health")
def health():
    r = get_resources()
    return {"status": "ok", "events": r.col.count()}


@app.post("/ask")
def ask(req: AskRequest):
    r = get_resources()
    return service.ask(req.question, req.k, r.col, r.emb, r.llm, req.with_answer, r.prices)
