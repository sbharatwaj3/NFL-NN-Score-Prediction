"""Collapse nflverse position codes into the simulator's ten buckets."""

POSITIONS = ("QB", "RB", "WR", "TE", "OL", "DL", "LB", "CB", "S", "ST")

_DIRECT = {
    "QB": "QB", "RB": "RB", "HB": "RB", "FB": "RB", "WR": "WR", "TE": "TE",
    "OL": "OL", "T": "OL", "OT": "OL", "G": "OL", "OG": "OL", "C": "OL",
    "DL": "DL", "DE": "DL", "DT": "DL", "NT": "DL",
    "LB": "LB", "ILB": "LB", "OLB": "LB", "MLB": "LB",
    "CB": "CB", "S": "S", "FS": "S", "SS": "S", "SAF": "S",
    "K": "ST", "P": "ST", "LS": "ST", "PR": "ST", "ST": "ST",
}


def position_bucket(position, depth_chart_position=None) -> str:
    """Return the bucket for a raw position code.

    nflverse rosters from 2016 on label both cornerbacks and safeties ``DB``;
    ``depth_chart_position`` separates them. A ``DB`` with no further detail is
    counted as a cornerback. Fullbacks listed elsewhere count as running backs.
    """
    detail = depth_chart_position if isinstance(depth_chart_position, str) else None
    if detail in ("FB", "HB"):
        return "RB"
    if position == "DB":
        return "S" if _DIRECT.get(detail) == "S" else "CB"
    for code in (position, detail):
        if code in _DIRECT:
            return _DIRECT[code]
    raise ValueError(f"unknown position {position!r} / {depth_chart_position!r}")
