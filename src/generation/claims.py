"""Structured answers: every number the model states is a Claim tied to one event, metric and window.
Claims are checked against the dataset itself, so a real number attached to the wrong event fails."""
import json
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

Metric = Literal["SPY", "US10Y", "DXY", "GOLD"]
Window = Literal["d0", "d5", "d20"]


class Claim(BaseModel):
    event_id: str = Field(description="An event id exactly as given in the records, e.g. CPI-2022-06-10")
    metric: Metric = Field(description="SPY (S&P 500), US10Y (10-year yield, in bp), DXY (dollar index), GOLD (GLD)")
    window: Window = Field(description="d0 = event day, d5 = 5 trading days, d20 = 20 trading days")
    value: float = Field(description="Signed move: percent for SPY/DXY/GOLD, basis points for US10Y")


class StructuredAnswer(BaseModel):
    summary: str
    claims: list[Claim] = Field(default_factory=list)
    cited_events: list[str] = Field(default_factory=list)
    limitations: str = ""


def parse_structured(text: str):
    """Returns (StructuredAnswer | None, error | None)."""
    start, end = text.find("{"), text.rfind("}")
    try:
        return StructuredAnswer.model_validate(json.loads(text[start:end + 1])), None
    except (ValueError, ValidationError) as e:
        return None, f"answer did not match the schema: {str(e)[:200]} (the response began with: {text[:100]!r})"


def metric_key(metric: str, window: str) -> str:
    return f"{metric}_{window}_{'bp' if metric == 'US10Y' else 'pct'}"


def verify_claims(claims, meta_by_id: dict, retrieved_ids, tol: float = 0.011) -> list:
    """Return a list of error strings; empty means every claim matches the dataset."""
    errors = []
    retrieved = set(retrieved_ids)
    for i, c in enumerate(claims, 1):
        label = f"claim {i} ({c.event_id} {c.metric} {c.window})"
        if c.event_id not in retrieved:
            errors.append(f"{label}: event was not retrieved")
            continue
        meta = meta_by_id.get(c.event_id)
        if meta is None:
            errors.append(f"{label}: event not found in the dataset")
            continue
        actual = meta.get(metric_key(c.metric, c.window))
        if actual is None:
            errors.append(f"{label}: no such measurement for this event")
            continue
        if abs(actual - c.value) > tol:
            errors.append(f"{label}: stated {c.value:+g} but the dataset has {actual:+.2f}")
    return errors


def load_meta(ids) -> dict:
    from src import config
    from src.retrieval.index import get_collection
    got = get_collection(config.CHROMA_DIR).get(ids=list(ids), include=["metadatas"])
    return dict(zip(got["ids"], got["metadatas"]))