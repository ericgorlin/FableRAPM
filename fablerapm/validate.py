"""Check the parse against the NBA's own box scores.

Our numbers come from play-by-play; the league publishes a separate official
box score for every game. If the wrong five players were ever on the floor in
our reconstruction, plus-minus would not match, and there is one plus-minus
per player per game to get wrong.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .build import load
from .sources import official_box

_STATS = {"points": "pts", "assists": "ast", "steals": "stl", "blocks": "blk",
          "turnovers": "tov", "rebounds_offensive": "oreb", "rebounds_defensive": "dreb",
          "fouls_personal": "pf"}


def validate_season(data_dir: Path, season: str) -> dict:
    games = load(data_dir, [season], "games")
    out = {"season": season, "games": len(games),
           "score_ok": float((games["score_diff"] <= 0).mean() * 100),
           "starters_guessed": int(games["starter_guesses"].sum()),
           "ghosts": int(games["ghost_events"].sum())}
    off = official_box(data_dir, season)
    if off is None:
        return out
    off = off.rename(columns={"person_id": "player_id"})
    off["game_id"] = off["game_id"].astype(str).str.zfill(10)
    off = off[off["minutes"].fillna("").astype(str).str.len() > 0]
    ours, theirs = set(games["game_id"]), set(off["game_id"])
    out["games_missing"] = len(theirs - ours)

    poss = load(data_dir, [season], "poss")
    pts = poss["pts"].to_numpy()
    pm = pd.concat([
        pd.DataFrame({"game_id": poss["game_id"], "player_id": poss[f"{side}{i}"],
                      "pm": sign * pts})
        for side, sign in (("o", 1), ("d", -1)) for i in range(1, 6)
    ]).groupby(["game_id", "player_id"])["pm"].sum().reset_index()
    m = (off[off["game_id"].isin(ours)]
         .merge(load(data_dir, [season], "box"), on=["game_id", "player_id"])
         .merge(pm, on=["game_id", "player_id"], how="left"))
    for a, b in _STATS.items():
        out[b] = float((m[a] == m[b]).mean() * 100)
    # technical free throws count in the official plus-minus but belong to no
    # possession, so compare games without any
    clean = set(games.loc[games["tech_pts"] == 0, "game_id"])
    m = m[m["game_id"].isin(clean)]
    gap = (m["plus_minus_points"] - m["pm"].fillna(0)).abs()
    out["pm_exact"] = float((gap == 0).mean() * 100)
    out["pm_within_2"] = float((gap <= 2).mean() * 100)
    return out


def validate(data_dir: Path, seasons: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Per-season report and a list of problems (empty when all is well)."""
    table = pd.DataFrame([validate_season(data_dir, s) for s in seasons])
    problems = []
    for r in table.to_dict("records"):
        if r["score_ok"] < 97:
            problems.append(f"{r['season']}: only {r['score_ok']:.1f}% of final scores match")
        # play-in games (at most eight a year) are known to be absent
        if r.get("games_missing", 0) > 8:
            problems.append(f"{r['season']}: {int(r['games_missing'])} games are missing; "
                            "re-run `fablerapm download` and `fablerapm build`")
        if np.isfinite(r.get("pm_within_2", np.nan)) and r["pm_within_2"] < 98:
            problems.append(f"{r['season']}: only {r['pm_within_2']:.1f}% of plus-minus within 2")
        if np.isfinite(r.get("pts", np.nan)) and r["pts"] < 99:
            problems.append(f"{r['season']}: only {r['pts']:.1f}% of player points match")
    return table, problems
