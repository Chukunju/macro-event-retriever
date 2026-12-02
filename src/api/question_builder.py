SURPRISE_OPTIONS = {"Any": None, "Hot (above the recent trend)": "hot", "Cold (below the recent trend)": "cold",
                    "In line with the trend": "inline"}
REGIME_OPTIONS = {"Any": None, "Hiking rates": "hiking", "Cutting rates": "cutting", "Holding rates steady": "steady"}
DIRECTION_OPTIONS = {"Any": None, "Rate hike": "hike", "Rate cut": "cut"}
SIZE_OPTIONS = {"Any": None, "25 basis points": 25, "50 basis points": 50, "75 basis points": 75}


def build_question(kind, surprise=None, regime=None, direction=None, size_bp=None, inflation=None, recent=False) -> str:
    lead = "How did markets react the last time " if recent else "How did markets react when "
    if kind == "CPI":
        said = {"hot": "came in hot", "cold": "came in cold", "inline": "came in in line"}.get(surprise, "was released")
        text = f"the CPI report {said}"
        text += {"hiking": " while the Fed was hiking", "cutting": " while the Fed was cutting",
                 "steady": " while the Fed was on hold"}.get(regime, "")
        if inflation is not None:
            text += f" with inflation around {inflation:g}%"
    else:
        verb = {"hike": "hiked", "cut": "cut"}.get(direction, "changed")
        text = f"the Fed {verb} interest rates"
        if size_bp:
            text += f" by {size_bp} basis points"
        if inflation is not None:
            text += f" when inflation was around {inflation:g}%"
    return lead + text + "?"
