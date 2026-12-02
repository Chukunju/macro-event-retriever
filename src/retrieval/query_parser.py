import re
from dataclasses import dataclass


@dataclass
class ParsedQuery:
    text: str
    event_type: str | None = None
    surprise_label: str | None = None
    fed_regime: str | None = None
    direction: str | None = None
    target_bp: float | None = None
    target_yoy: float | None = None
    target_mom: float | None = None
    recent: bool = False


CPI_RE = re.compile(r"\bcpi\b|consumer price|inflation (?:report|print|data|number|numbers|release|reading)")
FOMC_RE = re.compile(
    r"\bfomc\b|\bfed\b|federal reserve|\bpowell\b|rate (?:hike|cut|decision|increase|decrease)"
    r"|(?:hike|hiked|hikes|hiking|raise|raised|raises|raising|cut|cuts|cutting|lower|lowered|lowers|lowering)"
    r"\s+(?:interest\s+)?rates?")

HOT_RE = re.compile(r"\bhot(?:ter)?\b|higher than expected|above expectations|above consensus"
                    r"|stronger than expected|upside surprise|surpris\w* (?:high|upside)"
                    r"|to the upside|unexpectedly high|beats? expectations")
COLD_RE = re.compile(r"\bcold\b|\bcool(?:er|ed|ing)?\b|softer|lower than expected|below expectations"
                     r"|below consensus|weaker than expected|downside surprise")
INLINE_RE = re.compile(r"in line|inline|as expected|met expectations")

HIKING_RE = re.compile(r"hiking|tightening|raising rates|rate hikes?"
                       r"|(?:rates|fed)\s+(?:were|was|are|is)\s+(?:being\s+)?(?:raised|hiked|increased)")
CUTTING_RE = re.compile(r"cutting|easing|lowering rates|rate cuts?"
                        r"|(?:rates|fed)\s+(?:were|was|are|is)\s+(?:being\s+)?(?:cut|lowered|reduced)")
STEADY_RE = re.compile(r"holding rates|on hold|paused|\bpause\b|\bsteady\b|unchanged")

HIKE_DIR_RE = re.compile(r"\bhik(?:e|ed|es|ing)\b|\brais(?:e|ed|es|ing)\b|rate increase")
CUT_DIR_RE = re.compile(r"\bcut(?:s|ting)?\b|\blower(?:ed|s|ing)?\b|\bease(?:d|s)?\b|\beasing\b|rate decrease")

BP_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:bp|bps|basis[ -]points?)")
YOY_RE = re.compile(r"(?:inflation|cpi)(?:\s+\w+){0,3}?\s+"
                    r"(?:at|above|over|near|around|of|exceeding|topping|was|were|is|hit|reached)"
                    r"\s+(\d+(?:\.\d+)?)\s*%")
YOY_RE2 = re.compile(r"(\d+(?:\.\d+)?)\s*%\s+(?:annual\s+|yearly\s+)?inflation")
MOM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%\s*(?:m/m|mom|month[- ]over[- ]month|monthly)")
MOM_RE2 = re.compile(r"monthly\s+(?:cpi|inflation)(?:\s+\w+){0,3}?\s+"
                     r"(?:at|of|above|over|near|around|exceeding|was|were|is)\s+(\d+(?:\.\d+)?)\s*%")
MONTHLY_RE = re.compile(r"\bmonthly\b|\bm/m\b|\bmom\b|month[- ]over[- ]month")
ANNUAL_RE = re.compile(r"\bannual\b|\byearly\b|year[- ]over[- ]year|\byoy\b|\by/y\b")
RECENT_RE = re.compile(r"last time|most recent|latest|recently|previous time|prior time")


def _yoy(t: str):
    if MONTHLY_RE.search(t) and not ANNUAL_RE.search(t):
        return None
    m = YOY_RE.search(t) or YOY_RE2.search(t)
    return float(m.group(1)) if m else None


def parse_query(text: str) -> ParsedQuery:
    t = text.lower()
    p = ParsedQuery(text=text)

    if CPI_RE.search(t):
        p.event_type = "CPI"
    elif FOMC_RE.search(t):
        p.event_type = "FOMC"

    if HOT_RE.search(t):
        p.surprise_label = "hot"
    elif COLD_RE.search(t):
        p.surprise_label = "cold"
    elif INLINE_RE.search(t):
        p.surprise_label = "inline"
    if p.surprise_label:
        p.event_type = "CPI"

    if p.event_type == "CPI":
        if HIKING_RE.search(t):
            p.fed_regime = "hiking"
        elif CUTTING_RE.search(t):
            p.fed_regime = "cutting"
        elif STEADY_RE.search(t):
            p.fed_regime = "steady"
        m = MOM_RE.search(t) or MOM_RE2.search(t)
        if m:
            p.target_mom = float(m.group(1))
        p.target_yoy = _yoy(t)

    if p.event_type == "FOMC":
        hike, cut = bool(HIKE_DIR_RE.search(t)), bool(CUT_DIR_RE.search(t))
        if hike and not cut:
            p.direction = "hike"
        elif cut and not hike:
            p.direction = "cut"
        m = BP_RE.search(t)
        if m:
            p.target_bp = float(m.group(1))
        elif re.search(r"quarter[- ]point", t):
            p.target_bp = 25.0
        elif re.search(r"half[- ]point", t):
            p.target_bp = 50.0
        elif re.search(r"three[- ]quarter", t):
            p.target_bp = 75.0
        p.target_yoy = _yoy(t)

    p.recent = bool(RECENT_RE.search(t))
    return p
