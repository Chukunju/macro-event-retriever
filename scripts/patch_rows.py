import pathlib

p = pathlib.Path("src/api/service.py")
t = p.read_text(encoding="utf-8")
old = '"DXY_d0_pct", "GOLD_d0_pct"]'
new = '"DXY_d0_pct", "DXY_d5_pct", "DXY_d20_pct", "GOLD_d0_pct", "GOLD_d5_pct", "GOLD_d20_pct"]'
if "DXY_d5_pct" in t:
    raise SystemExit("already patched")
if t.count(old) != 1:
    raise SystemExit("NOT FOUND - paste me src/api/service.py")
p.write_text(t.replace(old, new), encoding="utf-8")
print("service.py patched")
