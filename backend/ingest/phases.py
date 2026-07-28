"""Innings-phase derivation, format-aware. Overs are 0-based (Cricsheet convention)."""

# Cricsheet match_type -> canonical format
FORMAT_MAP = {
    "T20": "T20",
    "IT20": "T20",
    "ODI": "ODI",
    "ODM": "ODI",
    "Test": "Test",
    "MDM": "Test",
}


def canonical_format(match_type: str) -> str:
    return FORMAT_MAP.get(match_type, match_type)


def derive_phase(fmt: str, over: int) -> str:
    if fmt == "T20":
        if over < 6:
            return "powerplay"
        if over < 15:
            return "middle"
        return "death"
    if fmt == "ODI":
        if over < 10:
            return "powerplay"
        if over < 40:
            return "middle"
        return "death"
    # Tests/first-class: proxy for overs since the (80-over) new ball
    o = over % 80
    if o < 16:
        return "new_ball"
    if o < 61:
        return "middle"
    return "old_ball"
