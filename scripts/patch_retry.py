import pathlib

p = pathlib.Path("src/generation/llm.py")
t = p.read_text(encoding="utf-8")
old = 'RETRYABLE = ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE")'
new = ('RETRYABLE = ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE",\n'
       '             "ReadError", "ConnectError", "RemoteProtocolError", "ConnectionReset", "WinError 10054")')
if "ReadError" in t:
    raise SystemExit("already patched")
if t.count(old) != 1:
    raise SystemExit("NOT FOUND - paste me src/generation/llm.py")
p.write_text(t.replace(old, new), encoding="utf-8")
print("llm.py patched")

with open("tests/test_llm.py", "a", encoding="utf-8") as f:
    f.write("""

class ReadError(Exception):
    pass


def test_dropped_connection_is_retried_then_falls_back():
    FakeClient.behaviour = {"model-a": ReadError("[WinError 10054] connection closed"), "model-b": '{"ok": 4}'}
    assert llm.gemini_llm("s", "u") == '{"ok": 4}'
    assert FakeClient.calls == ["model-a"] * 3 + ["model-b"]
""")
print("tests/test_llm.py patched")
