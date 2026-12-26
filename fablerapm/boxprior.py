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
# Official tracking and hustle counts, per minute. Volumes only: how often he
# does it, not whether the shot went in. Rebound chances and box-outs are left
# out on purpose: they only happen when a shot misses, so they smuggle the
# result of a possession into the "before looking at results" guess.
TRACKING = {
    "tracking": ["drives", "passes", "touches", "time_of_poss", "d_fga", "cs_fga", "pu_fga"],
    "hustle": ["deflections", "contested_shots_2_pt", "contested_shots_3_pt",
               "charges_drawn", "loose_balls_recovered", "screen_assists"],
}
FIRST_FULL_TRACKING = 2017      # first season (end year) with both kinds
TRACKED = [c for cols in TRACKING.values() for c in cols]
CROSS = [("usage_x_ast", "usage", "ast"), ("usage_sq", "usage", "usage")]
FEATURES = [r[0] for r in RATES] + ROLE + AGE + [c[0] for c in CROSS] + TRACKED
# Prior sd of each weight, in points per possession per sd of the stat. New
# tracking stats overlap heavily with the box score, so they start on a short
# leash; looser settings made next-season forecasts worse.
WEIGHT_SD = np.array([0.0015 if f in TRACKED else 0.03 for f in FEATURES])
FULL_SEASON = 1230              # games

CARRY = 0.3


@dataclass
class PlayerHistory:
    """Box counts of every player, season and fold, plus birth dates."""

    pids: np.ndarray            # all players, sorted
    counts: np.ndarray          # (season, fold, player, count)
    ends: np.ndarray            # season end years
    birth: np.ndarray           # decimal birth year, nan if unknown
    first: np.ndarray           # first season (end year) on record
    tracked: np.ndarray         # (season, player, stat) official season totals
    minutes: np.ndarray         # (season, player, stat) minutes; 0 = not recorded


def build_history(boxes: list[pd.DataFrame], ends: list[int], n_folds: int,
                  bio: pd.DataFrame, first: dict[int, int],
                  tracking: dict[str, dict[int, pd.DataFrame]] | None = None) -> PlayerHistory:
    pids = np.unique(np.concatenate([b["player_id"].to_numpy() for b in boxes]))
    arr = np.zeros((len(boxes), n_folds, len(pids), len(COUNTS)))
    for t, b in enumerate(boxes):
        b = b.assign(gp=(b["off_poss"].to_numpy() + b["def_poss"].to_numpy() > 0).astype(float))
        p = np.searchsorted(pids, b["player_id"].to_numpy())
        np.add.at(arr[t], (b["fold"].to_numpy(), p), b[COUNTS].to_numpy(float))
    bio = bio.set_index("player_id")
    return PlayerHistory(
        pids, arr, np.asarray(ends), bio["birth"].reindex(pids).to_numpy(float),
        np.array([first.get(int(p), 0) for p in pids]), *_tracked(pids, ends, tracking or {}))


def _tracked(pids, ends, tables) -> tuple[np.ndarray, np.ndarray]:
    total = np.zeros((len(ends), len(pids), len(TRACKED)))
    minutes = np.zeros_like(total)
    for source, cols in TRACKING.items():
        for end, df in tables.get(source, {}).items():
            if end not in ends:
                continue
            t = list(ends).index(end)
            df = df[df["player_id"].isin(pids)]
            at = np.searchsorted(pids, df["player_id"].to_numpy())
            for c in cols:
                v = pd.to_numeric(df[c], errors="coerce").to_numpy(float) if c in df else None
                if v is None or not np.nansum(v) > 0:
                    continue        # column exists but was not collected that year
                j = TRACKED.index(c)
                total[t, at, j] = np.nan_to_num(v)
                minutes[t, at, j] = df["min"].to_numpy(float)
    return total, minutes


def read_tracking(raw: Path) -> dict[str, dict[int, pd.DataFrame]]:
    """{'tracking' | 'hustle': {season end year: one row per player}}."""
    out: dict[str, dict[int, pd.DataFrame]] = {k: {} for k in TRACKING}
    for f in sorted((raw / "tracking").glob("*.csv")):
        out["tracking"][int(f.stem)] = pd.read_csv(f)
    for f in sorted((raw / "hustle").glob("*.parquet")):
        out["hustle"][int(f.stem)] = pd.read_parquet(f)
    return out


def read_bio(roster_dir: Path) -> pd.DataFrame:
    """player_id and birth (decimal year) from NBA rosters."""
    files = sorted(roster_dir.glob("*.csv")) if roster_dir.exists() else []
    if not files:
        return pd.DataFrame({"player_id": [], "birth": []})
    r = pd.concat([pd.read_csv(f, usecols=["player_id", "birth_date"]) for f in files])
    d = pd.to_datetime(r["birth_date"], format="%b %d, %Y", errors="coerce")
    r["birth"] = d.dt.year + d.dt.dayofyear / 365.25
    return r.groupby("player_id")["birth"].last().reset_index()


def read_debuts(roster_dir: Path) -> dict[int, int]:
    """player_id -> end year of his first NBA season, going by the years of
    experience on his rosters. Reaches back before the play-by-play does."""
    out: dict[int, int] = {}
    for f in sorted(roster_dir.glob("*.csv")) if roster_dir.exists() else []:
        r = pd.read_csv(f, usecols=["player_id", "season", "exp"])
        exp = pd.to_numeric(r["exp"].replace("R", 0), errors="coerce")
        for p, y in zip(r["player_id"][exp.notna()], (r["season"] - exp)[exp.notna()]):
            out[int(p)] = min(out.get(int(p), 9999), int(y))
    return out


def _tracked_score(h: PlayerHistory, j: int, near, wt) -> np.ndarray:
    """Shrunken z-score of one tracking stat; 0 (average) where unrecorded."""
    have = [u for u in near if h.minutes[u, :, j].sum() > 0]
    if not have:
        return np.zeros(len(h.pids))
    num, n = 0.0, 0.0
    for u in have:
        c, m = h.tracked[u, :, j], h.minutes[u, :, j]
        mean = c.sum() / m.sum()
        num, n = num + wt[u] * c / mean, n + wt[u] * m
    u = max(have, key=lambda u: wt[u])
    c, m = h.tracked[u, :, j], h.minutes[u, :, j]
    ok = m > 0
    mean = c.sum() / m.sum()
    var = np.average((c[ok] / m[ok] / mean - 1) ** 2 - 1 / (mean * m[ok]), weights=m[ok])
    var = max(var, 0.0025)
    # at least a couple of games' worth of doubt even for very frequent events
    k = max(1 / (mean * var), 100.0)
    return ((num + k) / (n + k) - 1) / np.sqrt(var)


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
             usable: list[int] | None = None, carry: float = CARRY,
             tracking: bool = True, aging: bool = False) -> np.ndarray:
    """(len(pids), len(FEATURES)) for season index ``t``.

    ``keep``: folds whose games may be used, in every season. ``usable``:
    season indices that may be looked at (forecasts must not see the future).
    If ``t`` itself is not usable the result is a projection: past stats,
    this season's age.

    ``aging`` adds one age curve shared by everybody. Ratings do without it: a
    player's own box scores and lineup results trace his career. Forecasts need
    it, because a season that has not happened has no box scores.
    """
    usable = list(range(len(h.ends)) if usable is None else usable)
    dist = {u: abs(int(h.ends[u] - h.ends[t])) for u in usable}
    now = min(dist, key=dist.get)      # t, or the last season before it
    near = [u for u in usable if dist[u] <= 4 and (carry > 0 or u == now)]
    wt = {u: carry ** (dist[u] - dist[now]) if u != now else 1.0 for u in near}
    season = {u: h.counts[u][keep].sum(0) for u in near}
    cols = {u: {c: season[u][:, i] for c, i in _C.items()} for u in near}
    real = pids > 0
    idx = np.searchsorted(h.pids, pids[real])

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

    gp = sum(wt[u] * cols[u]["gp"] for u in near)[idx]
    poss = sum(wt[u] * (cols[u]["off_poss"] + cols[u]["def_poss"]) / 2 for u in near)[idx]
    out["poss_per_game"] = (poss / (gp + 3) - 35) / 20
    # Playing time on the scale of a full 82-game season, so that shortened
    # and unfinished seasons (and training subsets) read the same.
    full = {u: FULL_SEASON * 960 / max(cols[u]["off_poss"].sum(), 1.0) for u in near}
    out["log_poss"] = np.log1p(sum(
        wt[u] * full[u] * (cols[u]["off_poss"] + cols[u]["def_poss"]) / 2
        for u in near)[idx] / 100) - 3.0

    age = np.clip(player_age(h, t)[idx], 18, 43) if aging else np.zeros(len(idx))
    out["age"] = (age - 27) / 5 * aging
    for kn in AGE_KNOTS:
        out[f"age_past_{kn}"] = np.maximum(age - kn, 0) / 5
    for name, a, c in CROSS:
        out[name] = out[a] * out[c]
    for j, name in enumerate(TRACKED):
        out[name] = (_tracked_score(h, j, near, wt)[idx] if tracking else np.zeros(len(idx)))
    Z = np.zeros((len(pids), len(FEATURES)))       # playoff twins have no box score
    Z[real] = np.column_stack([out[f] for f in FEATURES])
    return Z
