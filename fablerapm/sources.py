"""Where raw data comes from. All free, no API keys.

* **mirror** -- https://github.com/shufinskiy/nba_data publishes every
  season's play-by-play as one compressed CSV. Thirty seasons are a ~350 MB
  download that takes minutes, versus ~40,000 throttled API calls.
* **SportsDataverse** --
  https://github.com/sportsdataverse/sportsdataverse-data (CC BY 4.0): birth
  dates, tracking and hustle stats, official box scores to audit the parser,
  and play-by-play of the season in progress, refreshed daily.
"""

from __future__ import annotations

import ast
import io
import logging
import re
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from .config import LAST_MIRROR_END, season_end_year
from .events import CDN_COLUMNS, V2_COLUMNS, V3_COLUMNS

logger = logging.getLogger(__name__)

MIRROR = "https://raw.githubusercontent.com/shufinskiy/nba_data/main/datasets/"
PLAYER_LIST = ("https://raw.githubusercontent.com/swar/nba_api/master/"
               "src/nba_api/stats/library/data.py")
SPORTSDATAVERSE = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/"
FEEDS = {  # preference order; each game is taken from the first that has it
    "cdn": ("cdnnba", CDN_COLUMNS, 2021),
    "v2": ("nbastats", V2_COLUMNS, 1997),
    "v3": ("nbastatsv3", V3_COLUMNS, 1997),
}
LAST_V2 = 2025  # the playbyplayv2 endpoint was retired after 2024-25
FIRST_TRACKING, FIRST_HUSTLE = 2014, 2017
_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"),
    "Referer": "https://www.nba.com/",
}


def raw_dir(data_dir: Path) -> Path:
    return data_dir / "raw"


def _get(url: str, tries: int = 4) -> requests.Response | None:
    """GET with backoff. None means the server says there is no such file."""
    for attempt in range(tries):
        try:
            r = requests.get(url, headers=_HEADERS, timeout=60)
        except (requests.Timeout, requests.ConnectionError):
            if attempt == tries - 1:
                raise
        else:
            if r.status_code == 404:
                return None
            if r.status_code < 500 and r.status_code != 429:
                r.raise_for_status()
                return r
            if attempt == tries - 1:
                r.raise_for_status()
        time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def _save(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(content)
    tmp.replace(path)


def mirror_names(season: str) -> list[tuple[str, str]]:
    """(feed, file stem) pairs that may exist for a season."""
    end = season_end_year(season)
    out = []
    if end > LAST_MIRROR_END:
        return out
    for feed, (stem, _, first) in FEEDS.items():
        if end < first or (feed == "v2" and end > LAST_V2) or (feed == "v3" and end <= LAST_V2):
            continue
        out += [(feed, f"{stem}_{end - 1}"), (feed, f"{stem}_po_{end - 1}")]
    return out


def _extras(raw: Path, end: int) -> list[tuple[Path, str]]:
    out = [(raw / "rosters" / f"{end}.csv", f"nba_stats_rosters/rosters_{end}.csv")]
    if end >= FIRST_TRACKING:
        out.append((raw / "tracking" / f"{end}.csv",
                    f"nba_tracking_value/nba_tracking_value_{end}.csv"))
    if end >= FIRST_HUSTLE:      # the 2015-16 file is a copy of 2016-17
        out.append((raw / "hustle" / f"{end}.parquet",
                    f"nba_stats_hustle/leaguehustlestatsplayer_regular-season_totals_{end}.parquet"))
    if end > LAST_MIRROR_END:
        out.append((raw / f"current_{end}.parquet", f"nba_stats_pbp/nba_play_by_play_{end}.parquet"))
    return out


def download(data_dir: Path, seasons: list[str], refresh: bool = False) -> None:
    """Fetch mirror archives not already on disk (existing files are reused)."""
    jobs = []
    for season in seasons:
        for _, stem in mirror_names(season):
            path = raw_dir(data_dir) / f"{stem}.tar.xz"
            if refresh or not path.exists():
                jobs.append((path, MIRROR + path.name))
        for path, url in _extras(raw_dir(data_dir), season_end_year(season)):
            if refresh or not path.exists():
                jobs.append((path, SPORTSDATAVERSE + url))
    if not (raw_dir(data_dir) / "players.csv").exists() or refresh:
        _download_players(data_dir)
    if not jobs:
        return

    def fetch(job):
        path, url = job
        r = _get(url)
        if r is None:
            logger.info("not published: %s", path.name)
            return 0
        _save(path, r.content)
        return len(r.content)

    logger.info("downloading %d files", len(jobs))
    with ThreadPoolExecutor(6) as ex:
        total = sum(ex.map(fetch, jobs))
    logger.info("downloaded %.0f MB", total / 1e6)


def _download_players(data_dir: Path) -> None:
    r = _get(PLAYER_LIST)
    if r is None:
        logger.warning("player list not found; names will come from play-by-play")
        return
    text = r.text
    start = text.index("[", text.index("players ="))
    end = text.index("\n]", start) + 2
    rows = ast.literal_eval(text[start:end])  # literals only, never executed
    df = pd.DataFrame([(p[0], p[3]) for p in rows], columns=["player_id", "name"])
    _save(raw_dir(data_dir) / "players.csv", df.to_csv(index=False).encode())


def player_list(data_dir: Path) -> dict[int, str]:
    path = raw_dir(data_dir) / "players.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    return dict(zip(df["player_id"].astype(int), df["name"].astype(str)))


def raw_files(data_dir: Path, season: str) -> dict[str, int]:
    """Play-by-play files on disk for a season, with sizes. Recorded at build
    time, so a season built from a partial download is rebuilt once the rest
    arrives."""
    raw = raw_dir(data_dir)
    paths = [raw / f"{stem}.tar.xz" for _, stem in mirror_names(season)]
    paths.append(raw / f"current_{season_end_year(season)}.parquet")
    return {p.name: p.stat().st_size for p in paths if p.exists()}


def official_box(data_dir: Path, season: str) -> pd.DataFrame | None:
    """The league's official player box scores (downloaded once)."""
    end = season_end_year(season)
    path = raw_dir(data_dir) / "official" / f"{end}.parquet"
    if not path.exists():
        r = _get(f"{SPORTSDATAVERSE}nba_stats_player_boxscores/player_boxscores_{end}.parquet")
        if r is None:
            return None
        _save(path, r.content)
    return pd.read_parquet(path)


def read_archive(path: Path, columns: list[str]) -> pd.DataFrame:
    with tarfile.open(path, "r:xz") as tar:
        member = next(m for m in tar.getmembers() if m.name.endswith(".csv"))
        data = tar.extractfile(member).read()
    df = pd.read_csv(io.BytesIO(data), usecols=lambda c: c in columns, low_memory=False)
    return df.reindex(columns=columns)


def season_feeds(data_dir: Path, season: str) -> dict[str, pd.DataFrame]:
    """All raw rows on disk for a season, per feed, in feed column order."""
    frames: dict[str, list[pd.DataFrame]] = {}
    for feed, stem in mirror_names(season):
        path = raw_dir(data_dir) / f"{stem}.tar.xz"
        if path.exists():
            frames.setdefault(feed, []).append(read_archive(path, FEEDS[feed][1]))
    current = raw_dir(data_dir) / f"current_{season_end_year(season)}.parquet"
    if current.exists():
        frames.setdefault("v3", []).append(_current_season(current))
    return {f: pd.concat(x, ignore_index=True) for f, x in frames.items()}


def _current_season(path: Path) -> pd.DataFrame:
    """SportsDataverse play-by-play is stats.nba.com v3 with snake_case names.

    A game still being played when the file was made has no final period end;
    leave it for the next refresh.
    """
    snake = {re.sub(r"(?<!^)(?=[A-Z])", "_", c).lower(): c for c in V3_COLUMNS}
    df = pd.read_parquet(path, columns=list(snake)).rename(columns=snake)
    ended = df[(df["actionType"] == "period") & (df["subType"] == "end")]
    ended = ended.groupby("gameId")["period"].max()
    last = df.groupby("gameId")["period"].max()
    done = [g for g, p in last.items() if p >= 4 and ended.get(g, 0) == p]
    return df[df["gameId"].isin(done)][V3_COLUMNS]
