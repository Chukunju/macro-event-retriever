import json

from src.generation.llm import gemini_llm
from src.generation.prompt import SYSTEM_PROMPT, build_user_message


def _parse_json(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    try:
        data = json.loads(text[start:end + 1])
        if not isinstance(data, dict):
            raise ValueError("not an object")
    except ValueError:
        return {"summary": text.strip(), "cited_events": [], "limitations": "", "parse_error": True}
    data.setdefault("summary", "")
    data.setdefault("cited_events", [])
    data.setdefault("limitations", "")
    return data


def generate_answer(query: str, result, llm=None) -> dict:
    retrieved = [p.event_id for p in result.precedents]
    if not retrieved:
        return {"summary": "No historical precedents matched this question, so there is nothing to ground an answer in.",
                "cited_events": [], "limitations": "", "retrieved_events": []}

    llm = llm or gemini_llm
    text = llm(SYSTEM_PROMPT, build_user_message(query, result))
    out = _parse_json(text)
    out["retrieved_events"] = retrieved
    return out
