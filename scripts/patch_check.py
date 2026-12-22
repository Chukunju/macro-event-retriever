import pathlib

p = pathlib.Path("check_env.py")
t = p.read_text(encoding="utf-8")
if "google.genai" in t:
    raise SystemExit("already patched")
pairs = [('"sentence_transformers", "chromadb", "anthropic", "fastapi"',
          '"sentence_transformers", "chromadb", "google.genai", "fastapi"'),
         ('["FRED_API_KEY", "ANTHROPIC_API_KEY"]', '["FRED_API_KEY", "GEMINI_API_KEY"]')]
for old, new in pairs:
    if t.count(old) != 1:
        raise SystemExit("NOT FOUND: " + old + " - paste me check_env.py")
    t = t.replace(old, new)
p.write_text(t, encoding="utf-8")
print("check_env.py patched")
