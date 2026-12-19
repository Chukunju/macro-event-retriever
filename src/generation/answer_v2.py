"""Claim-verified answers: generate -> schema check -> verify every claim against the dataset
-> count-consistency check -> one retry with the errors fed back -> else verified=False.
Optional autocite: attach the retrieved event ids to uncited sentences whose numbers are all grounded."""
import re

from src.generation.claims import load_meta, parse_structured, verify_claims
from src.generation.counts import check_counts
from src.generation.llm import gemini_llm
from src.generation.prompt import SYSTEM_PROMPT, build_user_message
from src.generation.validator import ID_RE, SENTENCE_SPLIT, _allowed_sets, _numbers, _ungrounded, validate_answer

CLAIMS_ADDENDUM = """

Also include a fourth key, "claims": a list with one entry for every market move you state for a single event in the summary.
Each entry is {"event_id": "...", "metric": "...", "window": "...", "value": 0.0} where:
- metric is one of SPY (S&P 500), US10Y (10-year yield), DXY (dollar index), GOLD (GLD);
- window is d0 (event day), d5 (5 trading days) or d20 (20 trading days);
- value is the signed number exactly as written in that event's record (percent, or bp for US10Y).
Use the event_id of the record the number comes from. Numbers from the statistics block are not claims. Do not make a claim you did not state in the summary.

Citation reminder: every sentence in the summary that contains a digit, including a closing sentence about the statistics or the number of events, must end with at least one event ID in square brackets, for example [FOMC-2022-06-15]. If a sentence has no event-specific content, write it without digits.

A sentence that summarizes the statistics block (for example "reactions were mixed", a median, or a range) must also end with citations: list every event ID from the records, for example [CPI-2022-06-10][CPI-2022-07-13][CPI-2022-08-10]."""

SYSTEM_PROMPT_V2 = SYSTEM_PROMPT + CLAIMS_ADDENDUM

RETRY_HINT = ("\nFix every problem and return the JSON object only. A sentence with numbers but no citation "
              "must either end with the event IDs it relies on in square brackets or be rewritten without numbers. "
              "If a count is flagged, call the events shown \"the N retrieved events\" and use \"matching events\" "
              "only for the total given in the retrieval notes.")


def autocite(summary, retrieved_ids, source_text):
    """Append the retrieved ids to sentences that have numbers and no citation, but only when every
    number in the sentence appears in the source text. Returns (new_summary, list_of_fixed_sentences)."""
    allowed = _allowed_sets(source_text)
    tag = "".join(f"[{i}]" for i in retrieved_ids)
    out, fixed = [], []
    for s in SENTENCE_SPLIT.split((summary or "").strip()):
        if s and _numbers(s) and not ID_RE.search(s) and not _ungrounded(s, allowed):
            m = re.search(r"[.!?]+\s*$", s)
            fixed.append(s)
            s = (s[:m.start()] + " " + tag + s[m.start():]) if m else s + " " + tag
        out.append(s)
    return " ".join(out), fixed


def _out(ans, retrieved_ids, verified, errors, attempts, first, autocited):
    return {
        "summary": ans.summary if ans else "The model did not return a usable answer.",
        "cited_events": ans.cited_events if ans else [],
        "limitations": ans.limitations if ans else "",
        "claims": [c.model_dump() for c in ans.claims] if ans else [],
        "retrieved_events": list(retrieved_ids),
        "verified": verified,
        "errors": errors,
        "attempts": attempts,
        "first_attempt": first,
        "autocited": autocited,
    }


_autocite = autocite


def answer_with_claims(user_message, retrieved_ids, meta_by_id, llm, max_attempts=2,
                       use_base_validator=True, autocite=False, n_matching=None):
    msg, ans, errors, first, fixed = user_message, None, [], None, []
    for attempt in range(1, max_attempts + 1):
        text = llm(SYSTEM_PROMPT_V2, msg)
        ans, err = parse_structured(text)
        schema_errs = [err] if err else []
        claim_errs, base_errs, count_errs, fixed = [], [], [], []
        if ans is not None:
            if autocite:
                ans.summary, fixed = _autocite(ans.summary, retrieved_ids, user_message)
            claim_errs = verify_claims(ans.claims, meta_by_id, retrieved_ids)
            if use_base_validator:
                rep = validate_answer(
                    {"summary": ans.summary, "cited_events": ans.cited_events, "limitations": ans.limitations},
                    user_message, list(retrieved_ids))
                base_errs = list(rep.errors)
            count_errs = check_counts(ans.summary + " " + ans.limitations, n_matching)
        errors = schema_errs + claim_errs + base_errs + count_errs
        if attempt == 1:
            first = {"schema": schema_errs, "claims": claim_errs, "base": base_errs, "counts": count_errs}
        if not errors:
            return _out(ans, retrieved_ids, True, [], attempt, first, fixed)
        msg = (user_message + "\n\nYour previous answer failed these checks:\n"
               + "\n".join(f"- {e}" for e in errors) + RETRY_HINT)
    return _out(ans, retrieved_ids, False, errors, max_attempts, first, fixed)


def ask_verified(query, result, llm=None, **kw):
    ids = [p.event_id for p in result.precedents]
    if not ids:
        return {"summary": "No historical precedents matched this question, so there is nothing to ground an answer in.",
                "cited_events": [], "limitations": "", "claims": [], "retrieved_events": [],
                "verified": True, "errors": [], "attempts": 0, "autocited": [],
                "first_attempt": {"schema": [], "claims": [], "base": [], "counts": []}}
    return answer_with_claims(build_user_message(query, result), ids, load_meta(ids), llm or gemini_llm,
                              n_matching=result.exact_matches, **kw)