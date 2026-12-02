import re
from dataclasses import dataclass, field

ID_RE = re.compile(r"\b(?:CPI|FOMC)-\d{4}-\d{2}-\d{2}\b")
NUM_RE = re.compile(r"(?<![\w.])([+\-\u2212]?)(\d+(?:\.\d+)?)(\s?(?:%|bp\b))?")
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
EXTRA_ALLOWED = {2.0, 60.0}


@dataclass
class ValidationReport:
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _numbers(text: str) -> list:
    text = ID_RE.sub(" ", text)
    out = []
    for sign, num, unit in NUM_RE.findall(text):
        s = "-" if sign in ("-", "\u2212") else ("+" if sign == "+" else "")
        datalike = ("." in num) or bool(unit)
        out.append((s, round(float(num), 4), datalike))
    return out


def _allowed_sets(source: str):
    toks = _numbers(source)
    any_abs = {v for _, v, _ in toks} | EXTRA_ALLOWED
    data_abs = {v for _, v, d in toks if d}
    data_signed = {(-v if s == "-" else v) for s, v, d in toks if d}
    return any_abs, data_abs, data_signed


def _ungrounded(text: str, allowed) -> list:
    any_abs, data_abs, data_signed = allowed
    bad = []
    for s, v, datalike in _numbers(text):
        if not datalike:
            ok = v in any_abs
        elif s:
            ok = (-v if s == "-" else v) in data_signed
        else:
            ok = v in data_abs
        if not ok:
            bad.append(f"{s}{v:g}")
    return bad


def validate_answer(answer: dict, source_text: str, retrieved_ids: list) -> ValidationReport:
    rep = ValidationReport()
    summary = answer.get("summary", "") or ""
    limitations = answer.get("limitations", "") or ""

    if answer.get("parse_error"):
        rep.errors.append("the model did not return valid JSON")
        return rep

    mentioned = set(ID_RE.findall(summary)) | set(ID_RE.findall(limitations)) | set(answer.get("cited_events", []))
    unknown = sorted(mentioned - set(retrieved_ids))
    if unknown:
        rep.errors.append("cites events that were never retrieved: " + ", ".join(unknown))

    in_text = set(ID_RE.findall(summary))
    if retrieved_ids and not in_text:
        rep.errors.append("the summary contains no event citations")
    if set(answer.get("cited_events", [])) != in_text:
        rep.warnings.append("cited_events does not match the IDs cited in the summary text")

    allowed = _allowed_sets(source_text)
    for label, text in (("summary", summary), ("limitations", limitations)):
        bad = _ungrounded(text, allowed)
        if bad:
            rep.errors.append(f"numbers in the {label} that do not appear in the records, statistics or notes "
                              f"(or have a different sign): {', '.join(bad)}")

    for sentence in SENTENCE_SPLIT.split(summary.strip()):
        if not sentence:
            continue
        cited = bool(ID_RE.search(sentence))
        if _numbers(sentence) and not cited:
            rep.errors.append(f"a sentence with numbers has no citation: \"{sentence[:70]}\"")
        elif not cited:
            rep.warnings.append(f"an uncited sentence: \"{sentence[:70]}\"")
    return rep
