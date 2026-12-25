"""Parsed tables -> per-season arrays and sufficient statistics.

The whole model only ever needs X'X, X'y and y'y per season, so seven
million possessions are touched once and every fit afterwards is small dense
linear algebra.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .build import load

FIXED = ["intercept", "home", "playoffs", "margin", "margin_late", "home_playoffs",
         "margin_playoffs"]
N_FOLDS = 5


@dataclass
class Season:
    """One season of possessions. Lineups are column indices into ``pids``.

    Everyone who appears in the playoffs is listed twice: once as himself and
    once as a "playoff twin" with a negated id. On a playoff possession both
    are on the floor, so the twin's rating is how much he differs from his
    regular-season self.
    """

    season: str
    pids: np.ndarray        # real ids, sorted, then the playoff twins
    n_real: int
    twin: np.ndarray        # (n_real,) column of each player's twin, or -1
    off: np.ndarray         # (n, 5) indices into pids
    deff: np.ndarray        # (n, 5)
    y: np.ndarray           # points on the possession
    fixed: np.ndarray       # (n, len(FIXED)) nuisance covariates
    fold: np.ndarray        # (n,) game-level fold label
    game: np.ndarray        # (n,) integer game code
    games: pd.DataFrame     # game code -> id, phase, home, away
    home_off: np.ndarray
    margin: np.ndarray
    period: np.ndarray
    start_sec: np.ndarray
    off_team: np.ndarray
    box: pd.DataFrame       # player-game box rows, with fold
    shots: pd.DataFrame     # row (possession index), shooter, value, made

    @property
    def n(self) -> int:
        return len(self.y)

    @property
    def playoffs(self) -> np.ndarray:
        return self.fixed[:, FIXED.index("playoffs")] > 0

    def X(self, rows: np.ndarray | None = None) -> sparse.csr_matrix:
        """Player design: +1 offence, -1 defence, so both read 'higher = better'."""
        rows = np.arange(self.n) if rows is None else rows
        off, deff, po = self.off[rows], self.deff[rows], self.playoffs[rows]
        n, p = len(rows), len(self.pids)
        i = np.repeat(np.arange(n), 5)
        j = np.flatnonzero(po)
        k = np.repeat(j, 5)
        r = np.concatenate([i, i, k, k])
        c = np.concatenate([off.ravel(), p + deff.ravel(),
                            self.twin[off[j]].ravel(), p + self.twin[deff[j]].ravel()])
        v = np.concatenate([np.ones(5 * n), -np.ones(5 * n),
                            np.ones(5 * len(j)), -np.ones(5 * len(j))])
        return sparse.csr_matrix((v, (r, c)), shape=(n, 2 * p))

    def net(self, off: np.ndarray, deff: np.ndarray, rows=slice(None)) -> np.ndarray:
        """Attack minus defence on each possession, playoff twins included."""
        o, d = self.off[rows], self.deff[rows]
        out = off[o].sum(1) - deff[d].sum(1)
        po = self.playoffs[rows]
        if po.any():
            out[po] += off[self.twin[o[po]]].sum(1) - deff[self.twin[d[po]]].sum(1)
        return out


def fixed_effects(home_off, playoffs, margin, period, start_sec) -> np.ndarray:
    """Things that move scoring but are nobody's skill.

    ``margin``: teams ease off when ahead and press when behind, so without
    this good players are punished for their own leads. The late term lets
    the effect differ in the fourth quarter, where garbage time lives. Teams
    ease off less in the playoffs (1.6 points per 100 for a ten-point lead,
    against 2.5) and home court is worth more, so both get playoff terms.
    """
    m = np.clip(margin, -30, 30) / 10.0
    late = (period >= 4).astype(float)
    home, po = np.where(home_off, 0.5, -0.5), playoffs.astype(float)
    return np.column_stack([np.ones(len(m)), home, po, m, m * late, home * po, m * po])


def game_folds(game_ids: np.ndarray, k: int = N_FOLDS, seed: int = 0) -> np.ndarray:
    """Deterministic game-level folds, independent of row order."""
    order = np.argsort(np.argsort(game_ids))
    perm = np.random.default_rng(seed).permutation(len(game_ids))
    return perm[order] % k


def load_season(data_dir: Path, season: str, seed: int = 0) -> Season:
    poss = load(data_dir, [season], "poss")
    games = load(data_dir, [season], "games").sort_values("game_id", ignore_index=True)
    box = load(data_dir, [season], "box")
    shots = load(data_dir, [season], "shots")

    games["fold"] = game_folds(games["game_id"].to_numpy(), seed=seed)
    code = pd.Series(np.arange(len(games)), index=games["game_id"])
    gcode = poss["game_id"].map(code).to_numpy()

    off_ids = poss[["o1", "o2", "o3", "o4", "o5"]].to_numpy(np.int64)
    def_ids = poss[["d1", "d2", "d3", "d4", "d5"]].to_numpy(np.int64)
    pids = np.unique(np.concatenate([off_ids.ravel(), def_ids.ravel()]))

    # shots refer to possessions by their position within the game
    first = np.zeros(len(games), dtype=np.int64)
    counts = np.bincount(gcode, minlength=len(games))
    starts = pd.Series(np.arange(len(poss))).groupby(gcode).min()
    first[starts.index] = starts.to_numpy()
    assert (np.diff(gcode) >= 0).all() or _contiguous(gcode), "possessions must be grouped by game"
    assert counts.sum() == len(poss)
    shots = pd.DataFrame({
        "row": first[shots["game_id"].map(code).to_numpy()] + shots["poss"].to_numpy(np.int64),
        "shooter": shots["shooter"].to_numpy(np.int64),
        "value": shots["value"].to_numpy(np.int8),
        "made": shots["made"].to_numpy(bool),
        "rim": shots["rim"].to_numpy(bool),
    })
    box["fold"] = games["fold"].to_numpy()[box["game_id"].map(code).to_numpy()]

    period = poss["period"].to_numpy(np.int64)
    margin = poss["margin"].to_numpy(float)
    start = poss["start_sec"].to_numpy(float)
    home_off = poss["home_off"].to_numpy(bool)
    playoffs = (games["phase"] == "playoffs").to_numpy()[gcode]
    in_po = np.unique(np.concatenate([off_ids[playoffs].ravel(), def_ids[playoffs].ravel()]))
    twin = np.full(len(pids), -1)
    twin[np.searchsorted(pids, in_po)] = len(pids) + np.arange(len(in_po))
    return Season(
        season=season, pids=np.r_[pids, -in_po], n_real=len(pids), twin=twin,
        off=np.searchsorted(pids, off_ids), deff=np.searchsorted(pids, def_ids),
        y=poss["pts"].to_numpy(float),
        fixed=fixed_effects(home_off, playoffs, margin, period, start),
        fold=games["fold"].to_numpy()[gcode], game=gcode, games=games,
        home_off=home_off, margin=margin, period=period, start_sec=start,
        off_team=poss["off_team"].to_numpy(np.int64), box=box, shots=shots)


def _contiguous(g: np.ndarray) -> bool:
    return (np.diff(g) != 0).sum() + 1 == len(np.unique(g))


@dataclass
class Moments:
    """Sufficient statistics of one set of possessions."""

    A: np.ndarray    # (2p+f, 2p+f) = W'W with W = [players, fixed]
    b: np.ndarray    # W'y
    yy: float
    n: int

    def __add__(self, o):
        return Moments(self.A + o.A, self.b + o.b, self.yy + o.yy, self.n + o.n)


def moments(s: Season, rows: np.ndarray | None = None, y: np.ndarray | None = None,
            w: np.ndarray | None = None) -> Moments:
    y = s.y if y is None else y
    X, F = s.X(rows), s.fixed
    if rows is not None:
        y, F = y[rows], F[rows]
        w = None if w is None else w[rows]
    if w is not None:
        r = np.sqrt(w)
        X, F, y = sparse.diags(r) @ X, F * r[:, None], y * r
    p2, f = X.shape[1], F.shape[1]
    A = np.empty((p2 + f, p2 + f))
    A[:p2, :p2] = (X.T @ X).toarray()
    XF = X.T @ F
    A[:p2, p2:] = XF
    A[p2:, :p2] = XF.T
    A[p2:, p2:] = F.T @ F
    return Moments(A, np.r_[X.T @ y, F.T @ y], float(y @ y), len(y) if w is None else float(w.sum()))
