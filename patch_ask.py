import pathlib

p = pathlib.Path("run_ask.py")
t = p.read_text(encoding="utf-8")
if "Interpreted as" in t:
    raise SystemExit("already patched")
pairs = [
    ("from src.generation.validated import answer_with_validation\n",
     "from src.generation.context import retrieval_notes\nfrom src.generation.validated import answer_with_validation\n"),
    ("res = retrieve(query, get_collection(config.CHROMA_DIR), SentenceEmbedder(), k=5)\n",
     "res = retrieve(query, get_collection(config.CHROMA_DIR), SentenceEmbedder(), k=5)\n"
     "print(\"Interpreted as:\", retrieval_notes(res)[0].replace(\"Question interpreted as: \", \"\"), flush=True)\n"),
]
for old, new in pairs:
    if t.count(old) != 1:
        raise SystemExit("NOT FOUND - paste me run_ask.py")
    t = t.replace(old, new)
p.write_text(t, encoding="utf-8")
print("run_ask.py patched")
