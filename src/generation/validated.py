from src.generation.answer import generate_answer
from src.generation.llm import gemini_llm
from src.generation.prompt import build_user_message
from src.generation.validator import validate_answer


def answer_with_validation(query: str, result, llm=None, max_retries: int = 1) -> dict:
    llm = llm or gemini_llm
    retrieved = [p.event_id for p in result.precedents]
    source = build_user_message(query, result)

    ans = generate_answer(query, result, llm=llm)
    if not retrieved:
        ans["validation"] = {"ok": True, "errors": [], "warnings": [], "attempts": 0}
        return ans

    report = validate_answer(ans, source, retrieved)
    attempts = 1
    first_errors = list(report.errors)
    while not report.ok and attempts <= max_retries:
        feedback = (
            "\n\nYour previous answer failed these automatic checks:\n- "
            + "\n- ".join(report.errors)
            + "\nWrite a corrected answer. Use only numbers that appear exactly in the records, the statistics "
              "block, or the retrieval notes, cite every sentence that has numbers, and describe the CPI baseline "
              "as the previous six releases. Return the JSON object only."
        )
        ans = generate_answer(query, result, llm=lambda system, user: llm(system, user + feedback))
        report = validate_answer(ans, source, retrieved)
        attempts += 1

    ans["validation"] = {"ok": report.ok, "errors": report.errors, "warnings": report.warnings, "attempts": attempts,
                         "first_attempt_errors": first_errors}
    return ans
