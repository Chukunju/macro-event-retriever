import pathlib

p = pathlib.Path("src/generation/prompt.py")
t = p.read_text(encoding="utf-8")

if "do not add a direction word" in t:
    print("already patched")
    raise SystemExit

edits = [
    ("Do not round, convert, or compute new numbers (no averages, sums, or differences of your own).",
     "Do not round, convert, or compute new numbers (no averages, sums, or differences of your own). "
     "Write each signed number exactly as given and do not add a direction word that repeats the sign "
     "(write \"moved -1.08%\", not \"fell -1.08%\")."),
    ("Do not generalise from a handful of events as if it were a rule.",
     "Do not generalise from a handful of events as if it were a rule. If the question asks about only the "
     "single most recent case, also say how the other retrieved events compared, using the statistics block, "
     "so the reader can tell whether that case was typical."),
    ("so never say \"versus expectations\".",
     "so never say \"versus expectations\". Describe the baseline as \"the previous six releases\", "
     "never as a \"6-month\" or monthly average."),
]
for old, new in edits:
    if t.count(old) != 1:
        print("NOT FOUND:", old[:50])
        raise SystemExit("paste me prompt.py")
    t = t.replace(old, new)

p.write_text(t, encoding="utf-8")
print("patched")
