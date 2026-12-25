"""Player features for the prior mean: box score, role, age.

Everything the prior knows about a player before looking at lineup results.
The box counts come from the same events as the possessions, exist for all 30
seasons, and can be recomputed on any subset of games -- which is what makes
honest hold-outs and cross-fitting possible.

A season's stats are blended with the player's neighbouring seasons (weight
``CARRY`` per year of distance). Five games before an injury say little on
their own; without the blend such a season reads as a collapse.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

COUNTS = ["off_poss", "def_poss", "gp", "fg2a", "fg2m", "fg3a", "fg3m", "rima", "fta", "ftm",
          "oreb", "dreb", "ast", "ast3", "astd", "stl", "blk", "tov", "pf", "ofd"]
_C = {c: i for i, c in enumerate(COUNTS)}

# (name, numerator over the last axis of a count array, denominator)
RATES = [
    ("fg2m", lambda c: c["fg2m"], "off_poss"),
    ("fg2x", lambda c: c["fg2a"] - c["fg2m"], "off_poss"),
    ("fg3m", lambda c: c["fg3m"], "off_poss"),
    ("fg3x", lambda c: c["fg3a"] - c["fg3m"], "off_poss"),
    ("ftm", lambda c: c["ftm"], "off_poss"),
    ("ftx", lambda c: c["fta"] - c["ftm"], "off_poss"),
    ("rima", lambda c: c["rima"], "off_poss"),
    ("ast2", lambda c: c["ast"] - c["ast3"], "off_poss"),
    ("ast3", lambda c: c["ast3"], "off_poss"),
    ("astd", lambda c: c["astd"], "off_poss"),
    ("oreb", lambda c: c["oreb"], "off_poss"),
    ("tov", lambda c: c["tov"], "off_poss"),
    ("dreb", lambda c: c["dreb"], "def_poss"),
    ("stl", lambda c: c["stl"], "def_poss"),
    ("blk", lambda c: c["blk"], "def_poss"),
    ("pf", lambda c: c["pf"], "def_poss"),
    ("ofd", lambda c: c["ofd"], "def_poss"),
]
_USAGE = ("usage", lambda c: c["fg2a"] + c["fg3a"] + 0.44 * c["fta"] + c["tov"], "off_poss")
_AST = ("ast", lambda c: c["ast"], "off_poss")
ROLE = ["poss_per_game", "log_poss"]
AGE_KNOTS = [22, 25, 28, 31, 34]
AGE = ["age"] + [f"age_past_{k}" for k in AGE_KNOTS]
CROSS = [("usage_x_ast", "usage", "ast"), ("usage_sq", "usage", "usage")]
FEATURES = [r[0] for r in RATES] + ROLE + AGE + [c[0] for c in CROSS]
CARRY = 0.3


@dataclass
class PlayerHistory:
    """Box counts of every player, season and fold, plus birth dates."""

    pids: np.ndarray            # all players, sorted
    counts: np.ndarray          # (season, fold, player, count)
    ends: np.ndarray            # season end years
    birth: np.ndarray           # decimal birth year, nan if unknown
    first: np.ndarray           # first season (end year) on record


def build_history(boxes: list[pd.DataFrame], ends: list[int], n_folds: int,
                  bio: pd.DataFrame, first: dict[int, int]) -> PlayerHistory:
    pids = np.unique(np.concatenate([b["player_id"].to_numpy() for b in boxes]))
    arr = np.zeros((len(boxes), n_folds, len(pids), len(COUNTS)))
    for t, b in enumerate(boxes):
        b = b.assign(gp=(b["off_poss"].to_numpy() + b["def_poss"].to_numpy() > 0).astype(float))
        p = np.searchsorted(pids, b["player_id"].to_numpy())
        np.add.at(arr[t], (b["fold"].to_numpy(), p), b[COUNTS].to_numpy(float))
    bio = bio.set_index("player_id")
    return PlayerHistory(
        pids, arr, np.asarray(ends), bio["birth"].reindex(pids).to_numpy(float),
        np.array([first.get(int(p), 0) for p in pids]))


def read_bio(roster_dir: Path) -> pd.DataFrame:
    """player_id and birth (decimal year) from NBA rosters."""
    files = sorted(roster_dir.glob("*.csv")) if roster_dir.exists() else []
    if not files:
        return pd.DataFrame({"player_id": [], "birth": []})
    r = pd.concat([pd.read_csv(f, usecols=["player_id", "birth_date"]) for f in files])
    d = pd.to_datetime(r["birth_date"], format="%b %d, %Y", errors="coerce")
    r["birth"] = d.dt.year + d.dt.dayofyear / 365.25
    return r.groupby("player_id")["birth"].last().reset_index()


def player_age(h: PlayerHistory, t: int) -> np.ndarray:
    """Age on 1 February of the season. Without a birth date on record a
    player is assumed to have been 22 in his first season, or an ordinary 28
    if he was already around when the records start."""
    age = h.ends[t] + 0.085 - h.birth
    seen = h.first[h.first > 0]
    veteran = h.first == (seen.min() if len(seen) else 0)
    guess = np.where(veteran, 28.0, 22.0) + (h.ends[t] - h.first)
    return np.where(np.isfinite(age), age, guess)


def features(h: PlayerHistory, t: int, keep: list[int], pids: np.ndarray,
             usable: list[int] | None = None, carry: float = CARRY) -> np.ndarray:
    """(len(pids), len(FEATURES)) for season index ``t``.

    ``keep``: folds whose games may be used, in every season. ``usable``:
    season indices that may be looked at (forecasts must not see the future).
    If ``t`` itself is not usable the result is a projection: past stats,
    this season's age.
    """
    usable = list(range(len(h.ends)) if usable is None else usable)
    dist = {u: abs(int(h.ends[u] - h.ends[t])) for u in usable}
    now = min(dist, key=dist.get)      # t, or the last season before it
    near = [u for u in usable if dist[u] <= 4 and (carry > 0 or u == now)]
    wt = {u: carry ** (dist[u] - dist[now]) if u != now else 1.0 for u in near}
    season = {u: h.counts[u][keep].sum(0) for u in near}
    cols = {u: {c: season[u][:, i] for c, i in _C.items()} for u in near}
    idx = np.searchsorted(h.pids, pids)

    out = {}
    for name, fn, den in RATES + [_USAGE, _AST]:
        num, n = 0.0, 0.0
        for u in near:
            c, d = fn(cols[u]), cols[u][den]
            mean = c.sum() / max(d.sum(), 1.0)
            if u == now:
                cur_mean, cur = mean, (c, d)
            num = num + wt[u] * c / max(mean, 1e-9)   # in units of league average
            n = n + wt[u] * d
        c, d = cur
        ok = d > 0
        if cur_mean <= 0:
            out[name] = np.zeros(len(idx))
            continue
        # between-player variance = observed spread minus counting noise
        rel = c[ok] / d[ok] / cur_mean
        var = np.average((rel - 1) ** 2 - 1 / (cur_mean * d[ok]), weights=d[ok])
        var = max(var, 0.0025)
        k = 1 / (cur_mean * var)
        out[name] = (((num + k) / (n + k) - 1) / np.sqrt(var))[idx]

    poss = sum(wt[u] * (cols[u]["off_poss"] + cols[u]["def_poss"]) / 2 for u in near)[idx]
    gp = sum(wt[u] * cols[u]["gp"] for u in near)[idx]
    out["poss_per_game"] = (poss / (gp + 3) - 35) / 20
    scale = h.counts[now].sum((0, 1))[_C["off_poss"]] / max(
        season[now].sum(0)[_C["off_poss"]], 1.0)      # full season vs training folds
    out["log_poss"] = np.log1p(poss * scale / 100) - 3.0

    age = np.clip(player_age(h, t)[idx], 18, 43)
    out["age"] = (age - 27) / 5
    for kn in AGE_KNOTS:
        out[f"age_past_{kn}"] = np.maximum(age - kn, 0) / 5
    for name, a, c in CROSS:
        out[name] = out[a] * out[c]
    return np.column_stack([out[f] for f in FEATURES])
