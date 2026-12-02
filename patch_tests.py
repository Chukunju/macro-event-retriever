import pathlib

p = pathlib.Path("tests/test_generation.py")
t = p.read_text(encoding="utf-8")
old = 'assert "3 event(s) in the database match" in msg'
new = 'assert "3 event(s) in the database satisfy the filters" in msg'
if "satisfy the filters" in t:
    print("already patched")
    raise SystemExit
if t.count(old) != 1:
    raise SystemExit("NOT FOUND - paste me tests/test_generation.py")
t = t.replace(old, new)
t += '''

def test_numeric_targets_are_described_as_preferences_not_filters():
    r = _result()
    r.parsed.target_bp = 75.0
    msg = build_user_message("q", r)
    assert "preferred values = size about 75 bp" in msg and "not to filter" in msg
'''
p.write_text(t, encoding="utf-8")
print("patched")
