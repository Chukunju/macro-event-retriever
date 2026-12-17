"""Extra rule-graded ranking cases. Grades come from event metadata, not from the text the retrievers search.
2 = every condition holds, 1 = some hold, 0 = none (or wrong event type)."""

def _case(query, etype, **c):
    def grade(m):
        if m.get("event_type") != etype:
            return 0
        t = []
        if "label" in c: t.append(m.get("surprise_label") == c["label"])
        if "regime" in c: t.append(m.get("fed_regime") == c["regime"])
        if "direction" in c: t.append(m.get("direction") == c["direction"])
        bp = abs(m.get("change_bp") or 0)
        if "bp" in c: t.append(bp == c["bp"])
        if "bp_min" in c: t.append(bp >= c["bp_min"])
        if "years" in c:
            lo, hi = c["years"] if isinstance(c["years"], tuple) else (c["years"], c["years"])
            t.append(lo <= (m.get("year") or 0) <= hi)
        yoy = m.get("cpi_yoy_pct") if etype == "CPI" else m.get("latest_cpi_yoy_pct")
        if "yoy_min" in c: t.append(yoy is not None and yoy >= c["yoy_min"])
        if "yoy_max" in c: t.append(yoy is not None and yoy <= c["yoy_max"])
        mom = m.get("cpi_mom_pct")
        if "mom_min" in c: t.append(mom is not None and mom >= c["mom_min"])
        if "mom_max" in c: t.append(mom is not None and mom <= c["mom_max"])
        tgt = m.get("fed_target")
        if "target_min" in c: t.append(tgt is not None and tgt >= c["target_min"])
        if "target_max" in c: t.append(tgt is not None and tgt <= c["target_max"])
        return 2 if all(t) else 1 if any(t) else 0
    return dict(query=query, grade=grade)

EXTRA_CASES = [
    # ---- CPI ----
    _case("inflation surprised to the upside while the central bank was raising rates", "CPI", label="hot", regime="hiking"),
    _case("cooler than usual inflation reading in the middle of an easing cycle", "CPI", label="cold", regime="cutting"),
    _case("inflation running near nine percent year over year", "CPI", yoy_min=8.5),
    _case("price growth close to zero, deflation worries", "CPI", yoy_max=0.5),
    _case("very strong monthly price jump of more than 0.6 percent", "CPI", mom_min=0.6),
    _case("hot inflation report during the 2022 tightening", "CPI", label="hot", years=2022),
    _case("inflation in line with trend while the Fed was hiking", "CPI", label="inline", regime="hiking"),
    _case("cold inflation print while rates were rising", "CPI", label="cold", regime="hiking"),
    _case("price pressures building in 2021 with rates near zero", "CPI", label="hot", years=2021),
    _case("soft inflation data after the 2020 pandemic shock", "CPI", label="cold", years=2020),
    _case("inflation above six percent", "CPI", yoy_min=6.0),
    _case("hot inflation reading during the 2008 oil price spike", "CPI", label="hot", years=2008),
    _case("cold inflation during the global financial crisis", "CPI", label="cold", years=(2008, 2009)),
    _case("hot inflation when the policy rate was above five percent", "CPI", label="hot", target_min=5.0),
    _case("inflation in line with trend while rates were steady near zero", "CPI", label="inline", regime="steady", target_max=0.25),
    _case("cooling inflation prints while price growth was still above four percent", "CPI", label="cold", yoy_min=4.0),
    # ---- FOMC ----
    _case("the Fed raised rates by three quarters of a point", "FOMC", direction="hike", bp=75),
    _case("half point rate reduction", "FOMC", direction="cut", bp=50),
    _case("quarter point rate reduction", "FOMC", direction="cut", bp=25),
    _case("the Fed tightened policy in 2022", "FOMC", direction="hike", years=2022),
    _case("gradual tightening between 2004 and 2006", "FOMC", direction="hike", years=(2004, 2006)),
    _case("emergency easing as the 2008 financial crisis hit", "FOMC", direction="cut", years=(2007, 2008), bp_min=50),
    _case("rate cuts after the dot-com bust in 2001", "FOMC", direction="cut", years=2001),
    _case("liftoff: first hikes from near-zero rates", "FOMC", direction="hike", target_max=0.75),
    _case("the Fed hiked while inflation was above seven percent", "FOMC", direction="hike", yoy_min=7.0),
    _case("the Fed cut while inflation was above three percent", "FOMC", direction="cut", yoy_min=3.0),
    _case("a half point rate increase", "FOMC", direction="hike", bp=50),
    _case("insurance rate cuts in 2019", "FOMC", direction="cut", years=2019),
    _case("tightening when the policy rate was already above five percent", "FOMC", direction="hike", target_min=5.0),
    _case("rate increases in 2000 near the dot-com peak", "FOMC", direction="hike", years=2000),
    _case("cuts in 2007 as the housing market weakened", "FOMC", direction="cut", years=2007),
    _case("rate increases in 2017 and 2018", "FOMC", direction="hike", years=(2017, 2018)),
    _case("a 75 basis point hike with inflation above 8 percent", "FOMC", direction="hike", bp=75, yoy_min=8.0),
    _case("a 50 basis point cut when rates were above 3 percent", "FOMC", direction="cut", bp=50, target_min=3.0),
    _case("a very large cut of 75 basis points or more", "FOMC", direction="cut", bp_min=75),
]
