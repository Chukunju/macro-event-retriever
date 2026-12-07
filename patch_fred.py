import re, pathlib
p = pathlib.Path("src/ingest/fred.py")
print("file:", p.resolve())
t = p.read_text(encoding="utf-8")
if 'dropna(subset=["value"])' in t:
    print("already patched")
else:
    new, n = re.subn(
        r'^([ \t]*)(df = df\.sort_values\(.*\))[ \t]*$',
        r'\1\2\n\1df = df.dropna(subset=["value"])  # months the BLS never published',
        t, count=1, flags=re.M)
    if n:
        p.write_text(new, encoding="utf-8")
        print("patched")
    else:
        print("NOT FOUND - paste me the build_cpi_releases function")
