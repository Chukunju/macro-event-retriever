import pathlib


def patch(path, edits):
    p = pathlib.Path(path)
    t = p.read_text(encoding="utf-8")
    if "first_attempt_errors" in t:
        print(path, "already patched")
        return
    for old, new in edits:
        if t.count(old) != 1:
            raise SystemExit(f"NOT FOUND in {path}: {old[:50]!r} - paste me the file")
        t = t.replace(old, new)
    p.write_text(t, encoding="utf-8")
    print(path, "patched")


patch("src/generation/validated.py", [
    ("    attempts = 1\n    while not report.ok",
     "    attempts = 1\n    first_errors = list(report.errors)\n    while not report.ok"),
    ('"warnings": report.warnings, "attempts": attempts}',
     '"warnings": report.warnings, "attempts": attempts,\n                         "first_attempt_errors": first_errors}'),
])

patch("run_ask.py", [
    ("for w in v[\"warnings\"]:",
     "if v[\"ok\"] and v.get(\"first_attempt_errors\"):\n"
     "    print(\"(the first attempt failed and was repaired; its problems were:)\")\n"
     "    for e in v[\"first_attempt_errors\"]:\n"
     "        print(\"  -\", e)\n"
     "for w in v[\"warnings\"]:"),
])
