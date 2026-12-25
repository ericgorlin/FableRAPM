"""Raw feeds -> parsed tables, one directory per season, in parallel.

``data/parsed/<season>/`` holds four parquet files:

    poss    one row per possession: ten players, points, shot counts, margin
    shots   one row per shot / free throw, linked to its possession
    box     per player per game totals derived from the same events
    games   one row per game: teams, score, which feed, and the audit trail
"""

from __future__ import annotations

import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from .events import parse_cdn, parse_v2, parse_v3, v3_roster
from .parse import BOX_COLUMNS, POSS_COLUMNS, SHOT_COLUMNS, parse_game
from .sources import player_list, raw_files, season_feeds

logger = logging.getLogger(__name__)

TABLES = ("poss", "shots", "box", "games")
PHASES = {"002": "regular", "004": "playoffs", "005": "playin", "006": "regular"}


def season_dir(data_dir: Path, season: str) -> Path:
    return data_dir / "parsed" / season


def is_built(data_dir: Path, season: str) -> bool:
    return all((season_dir(data_dir, season) / f"{t}.parquet").exists() for t in TABLES)


def is_current(data_dir: Path, season: str) -> bool:
    """Built, and from exactly the raw files now on disk (or none remain)."""
    if not is_built(data_dir, season):
        return False
    now = raw_files(data_dir, season)
    path = season_dir(data_dir, season) / "sources.json"
    return not now or (path.exists() and json.loads(path.read_text()) == now)


def _iter_games(feed: str, df: pd.DataFrame, names: dict[int, str]):
    gid_col = df.columns[0]
    df = df[df[gid_col].notna()]
    if feed == "v3":
        roster = v3_roster(
            df[["personId", "teamId", "playerName", "playerNameI"]]
            .itertuples(index=False, name=None), names)
        fn = lambda gid, rows: parse_v3(gid, rows, roster)
    else:
        fn = parse_cdn if feed == "cdn" else parse_v2
    for gid, rows in df.groupby(gid_col, sort=True):
        gid = str(int(gid)).zfill(10)
        yield gid, (lambda gid=gid, rows=rows: fn(gid, rows.itertuples(index=False, name=None)))


def build_season(data_dir: Path, season: str) -> dict:
    used = raw_files(data_dir, season)
    feeds = season_feeds(data_dir, season)
    if not feeds:
        raise FileNotFoundError(
            f"No raw play-by-play for {season}. Run `fablerapm download --seasons {season}`.")
    full_names = player_list(data_dir)
    poss, shots, box, games, names = [], [], [], [], {}
    done, failed = set(), {}
    for feed in ("cdn", "v2", "v3"):
        if feed not in feeds:
            continue
        for gid, load in _iter_games(feed, feeds[feed], full_names):
            if gid in done or gid[:3] not in PHASES:
                continue
            try:
                g = load()
                p = parse_game(g)
                if p.audit["poss"] < 100:
                    raise ValueError(f"only {p.audit['poss']} possessions")
            except Exception as exc:  # recorded, and retried on the next feed
                failed[gid] = f"{feed}: {type(exc).__name__}: {exc}"
                continue
            done.add(gid)
            failed.pop(gid, None)
            poss += p.poss
            shots += p.shots
            box += p.box
            names.update({k: v for k, v in g.names.items() if k not in names})
            a = p.audit
            games.append({
                "game_id": gid, "season": season, "phase": PHASES[gid[:3]], "feed": feed,
                "home": g.home, "away": g.away,
                "home_pts": a["score"][str(g.home)], "away_pts": a["score"][str(g.away)],
                "score_diff": a.get("score_diff", -1),
                **{k: a.get(k, 0) for k in (
                    "poss", "tech_pts", "starter_guesses", "sub_repairs", "ghost_events",
                    "forced_switches", "bad_lineups", "lost_points", "unattributed")},
            })

    tables = {
        "poss": _shrink(pd.DataFrame(poss, columns=POSS_COLUMNS)),
        "shots": _shrink(pd.DataFrame(shots, columns=SHOT_COLUMNS)),
        "box": _shrink(pd.DataFrame(box, columns=BOX_COLUMNS)),
        "games": pd.DataFrame(games),
    }
    names.update({p: full_names[p] for p in names if p in full_names})
    out = season_dir(data_dir, season)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sources.json").unlink(missing_ok=True)   # until everything is written
    pd.DataFrame(sorted(names.items()), columns=["player_id", "name"]).to_csv(
        out / "players.csv", index=False, encoding="utf-8")
    pd.DataFrame(sorted(failed.items()), columns=["game_id", "error"]).to_csv(
        out / "failed.csv", index=False)
    for name, df in tables.items():
        tmp = out / f"{name}.parquet.part"
        df.to_parquet(tmp, index=False, compression="zstd")
        tmp.replace(out / f"{name}.parquet")
    (out / "sources.json").write_text(json.dumps(used, indent=1))
    gm = tables["games"]
    return {
        "season": season, "games": len(gm), "failed": len(failed),
        "playoff_games": int((gm["phase"] == "playoffs").sum()),
        "poss": len(tables["poss"]),
        "score_mismatch": int((gm["score_diff"] > 0).sum()),
        "starter_guesses": int(gm["starter_guesses"].sum()),
        "ghost_events": int(gm["ghost_events"].sum()),
        "bad_lineups": int(gm["bad_lineups"].sum()),
    }


def _shrink(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.columns:
        if c == "game_id":
            df[c] = df[c].astype("category")
        elif c in ("start_sec", "end_sec"):
            df[c] = df[c].astype("float32")
        elif df[c].dtype == np.int64:
            df[c] = pd.to_numeric(df[c], downcast="integer")
    return df


def _widen(df: pd.DataFrame) -> pd.DataFrame:
    """Small integers are for storage only: adding two int8 columns silently
    wraps around at 127."""
    small = [c for c in df.columns if pd.api.types.is_signed_integer_dtype(df[c].dtype)]
    return df.astype({c: np.int64 for c in small})


def build(data_dir: Path, seasons: list[str], workers: int | None = None,
          force: bool = False) -> list[dict]:
    todo = [s for s in seasons if force or not is_current(data_dir, s)]
    if not todo:
        return []
    workers = workers or min(os.cpu_count() or 1, len(todo))
    if workers == 1:
        return [_logged(build_season(data_dir, s)) for s in todo]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        return [_logged(r) for r in ex.map(build_season, [data_dir] * len(todo), todo)]


def _logged(r: dict) -> dict:
    logger.info("%(season)s: %(games)d games (%(playoff_games)d playoff), %(poss)d possessions, "
                "%(failed)d failed, %(score_mismatch)d score mismatches", r)
    return r


def load(data_dir: Path, seasons: list[str], table: str,
         columns: list[str] | None = None) -> pd.DataFrame:
    """Concatenate one table over seasons, adding ``season`` and ``phase``."""
    frames = []
    for s in seasons:
        path = season_dir(data_dir, s) / f"{table}.parquet"
        if not path.exists():
            raise FileNotFoundError(
                f"{s} is not built. Run `fablerapm build --seasons {s}`.")
        df = _widen(pd.read_parquet(path, columns=columns))
        if "game_id" in df and table != "games":
            df["game_id"] = df["game_id"].astype(str)
        df["season"] = s
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def load_names(data_dir: Path, seasons: list[str]) -> dict[int, str]:
    names: dict[int, str] = {}
    for s in seasons:
        path = season_dir(data_dir, s) / "players.csv"
        if path.exists():
            df = pd.read_csv(path)
            for p, n in zip(df["player_id"], df["name"]):
                # prefer full names over the live feed's "J. Smith"
                if int(p) not in names or ". " in names[int(p)][:4]:
                    names[int(p)] = str(n)
    full = player_list(data_dir)
    return {p: full.get(p, n) for p, n in names.items()}
