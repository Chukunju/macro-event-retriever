import sys
import time

from src import config

FALLBACK_MODELS = ["gemini-3.5-flash", "gemini-3.7-flash", "gemini-3.5-flash-lite"]
RETRY_WAITS = (0, 4, 12)
REQUEST_TIMEOUT_MS = 45000
START_BUDGET = 8192
MAX_BUDGET = 16384
RETRYABLE = ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE",
             "ReadError", "ConnectError", "RemoteProtocolError", "ConnectionReset", "WinError 10054")
SKIP_MODEL = ("404", "NOT_FOUND", "504", "DEADLINE_EXCEEDED", "timed out", "Timeout", "TIMEOUT")


def _model_chain() -> list:
    chain = []
    for m in [config.LLM_MODEL] + FALLBACK_MODELS:
        if m and m not in chain:
            chain.append(m)
    return chain


def _log(msg: str):
    print(f"[llm] {msg}", file=sys.stderr, flush=True)


def _truncated(resp) -> bool:
    cands = getattr(resp, "candidates", None) or []
    return bool(cands) and "MAX_TOKENS" in str(getattr(cands[0], "finish_reason", ""))


def gemini_llm(system: str, user: str, max_tokens: int = START_BUDGET) -> str:
    key = config.GEMINI_API_KEY
    if not key or "your_" in key or "paste_" in key:
        raise RuntimeError("GEMINI_API_KEY missing. Add it to .env")

    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=key,
        http_options=types.HttpOptions(
            timeout=REQUEST_TIMEOUT_MS,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )

    def make_cfg(budget: int):
        return types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.2,
            max_output_tokens=budget,
            response_mime_type="application/json",
        )

    last = None
    for model in _model_chain():
        _log(f"asking {model} ...")
        budget = max_tokens
        for wait in RETRY_WAITS:
            if wait:
                _log(f"{model} busy, retrying in {wait}s")
                time.sleep(wait)
            try:
                resp = client.models.generate_content(model=model, contents=user, config=make_cfg(budget))
                if _truncated(resp) and budget < MAX_BUDGET:
                    budget = min(budget * 2, MAX_BUDGET)
                    _log(f"{model} ran out of output tokens, retrying with a budget of {budget}")
                    continue
                if not resp.text:
                    raise RuntimeError("Gemini returned an empty response (blocked, or out of output tokens)")
                if model != config.LLM_MODEL:
                    _log(f"answered by fallback model {model}")
                return resp.text
            except Exception as e:
                last = e
                desc = f"{type(e).__name__} {e}"
                if any(s in desc for s in SKIP_MODEL):
                    _log(f"{model} not available or too slow ({type(e).__name__}), skipping it")
                    break
                if not any(s in desc for s in RETRYABLE):
                    raise
        else:
            _log(f"{model} unavailable after retries, trying the next model")
    raise last
