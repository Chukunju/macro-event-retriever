"""Gemini adapter for run_agent: one model turn with tool declarations. Tool calling is done by hand
(automatic function calling is off) so every call and result is logged and checked."""
import time

from src import config
from src.generation.llm import REQUEST_TIMEOUT_MS, RETRYABLE, RETRY_WAITS
from src.generation.tools import tool_specs

_KEEP = {"type", "description", "properties", "required", "items", "minimum", "maximum",
         "minLength", "maxLength", "minItems", "maxItems"}


def _clean(s):
    """Reduce a pydantic JSON schema to the subset Gemini accepts."""
    if not isinstance(s, dict):
        return s
    out = {}
    for k, v in s.items():
        if k == "properties":
            out[k] = {n: _clean(x) for n, x in v.items()}
        elif k in _KEEP:
            out[k] = _clean(v) if k == "items" else v
    if isinstance(out.get("type"), str):
        out["type"] = out["type"].upper()
    return out


def gemini_step(model=None):
    key = config.GEMINI_API_KEY
    if not key or "your_" in key or "paste_" in key:
        raise RuntimeError("GEMINI_API_KEY missing. Add it to .env")
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=key, http_options=types.HttpOptions(
        timeout=90000, retry_options=types.HttpRetryOptions(attempts=1)))
    tool = types.Tool(function_declarations=[
        types.FunctionDeclaration(name=s["name"], description=s["description"], parameters=_clean(s["parameters"]))
        for s in tool_specs()])
    name = model or config.LLM_MODEL

    def step(system, messages, allow_tools):
        contents = []
        for m in messages:
            if m["role"] == "user":
                contents.append(types.Content(role="user", parts=[types.Part(text=m["text"])]))
            elif m["role"] == "model":
                contents.append(m["raw"])
            else:
                contents.append(types.Content(role="user", parts=[
                    types.Part.from_function_response(name=n, response={"result": r}) for n, r in m["results"]]))
        cfg = types.GenerateContentConfig(
            system_instruction=system, temperature=0.2, max_output_tokens=8192, tools=[tool],
            tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(
                mode="AUTO" if allow_tools else "NONE")),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
        last = None
        for wait in RETRY_WAITS:
            if wait:
                time.sleep(wait)
            try:
                resp = client.models.generate_content(model=name, contents=contents, config=cfg)
                break
            except Exception as e:
                last = e
                if not any(x in str(e) for x in RETRYABLE + ("504", "DEADLINE_EXCEEDED", "timed out", "Timeout")):
                    raise
        else:
            raise last
        content = resp.candidates[0].content
        parts = content.parts or []
        calls = [(p.function_call.name, dict(p.function_call.args or {}))
                 for p in parts if getattr(p, "function_call", None)]
        text = "".join(p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", False))
        return text, calls, content

    return step