"""Season names and default paths."""

from __future__ import annotations

import datetime
import os
import re
from pathlib import Path

FIRST_SEASON_END = 1997    # play-by-play with substitutions starts in 1996-97
LAST_MIRROR_END = 2026     # later seasons come from SportsDataverse instead


def default_data_dir() -> Path:
    env = os.environ.get("FABLERAPM_DATA_DIR")
    return Path(env) if env else Path(__file__).resolve().parent.parent / "data"


def current_season_end_year(today: datetime.date | None = None) -> int:
    today = today or datetime.date.today()
    return today.year + 1 if today.month >= 10 else today.year


def newest_season_end() -> int:
    return max(LAST_MIRROR_END, current_season_end_year())


def season_str(end_year: int) -> str:
    """1997 -> '1996-97'"""
    return f"{end_year - 1}-{str(end_year)[-2:]}"


def season_end_year(season: str) -> int:
    """'1996-97' -> 1997. Also accepts the bare end year, '1997'."""
    s = season.strip()
    if re.fullmatch(r"\d{4}", s):
        return int(s)
    m = re.fullmatch(r"(\d{4})-(\d{2})", s)
    if not m or (int(m.group(1)) + 1) % 100 != int(m.group(2)):
        raise ValueError(f"Not a season: {season!r} (expected e.g. 2023-24)")
    return int(m.group(1)) + 1


def parse_seasons(spec: str) -> list[str]:
    """'all', '2019-20', '2005-06:2010-11', 'recent-5', or a comma-separated mix."""
    ends: set[int] = set()
    for part in filter(None, (p.strip() for p in spec.split(","))):
        low = part.lower()
        if low == "all":
            lo, hi = FIRST_SEASON_END, newest_season_end()
        elif low.startswith("recent-"):
            hi = newest_season_end()
            lo = max(hi - int(low.split("-")[1]) + 1, FIRST_SEASON_END)
        elif ":" in part:
            a, b = part.split(":")
            lo, hi = season_end_year(a), season_end_year(b)
        else:
            lo = hi = season_end_year(part)
        if lo < FIRST_SEASON_END:
            raise ValueError(f"Play-by-play starts in {season_str(FIRST_SEASON_END)}")
        if lo > hi:
            raise ValueError(f"Empty season range {part!r}")
        ends.update(range(lo, hi + 1))
    if not ends:
        raise ValueError("No seasons given")
    return [season_str(y) for y in sorted(ends)]
