"""Honest comparisons: which way of rating players predicts unseen games?

Two tests, both scored on actual points per possession given who was on the
floor:

``holdout``   hide a random fifth of games in every season, fit on the rest,
              predict the hidden ones; repeat for all five fifths.
``forecast``  fit on seasons up to s, predict every possession of season
              s + 1 knowing only the lineups.

Ratings, box weights, shooting percentages and rookie levels only ever see
the games they are allowed to. A few global constants (the five prior settings
in ``ratings.LEARNED``, and the overlap and luck strengths) were set once using
all seasons; relearning them without the scored games changes totals by about
1%.

Scores are log-likelihood gains in nats over a baseline that knows home
court, margin and season but no players: gain = (SSE_0 - SSE) / (2 sigma^2).
A single possession is almost pure noise, so R^2 is tiny for *every* rating
system; total nats with a game-clustered standard error is the scale on which
differences between methods can actually be judged.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .boxprior import (
    CARRY, FEATURES, WEIGHT_SD, PlayerHistory, build_history, features, player_age,
)
from .dataset import FIXED, N_FOLDS, Moments, Season, moments
from .luck import DEFENCE, Luck, response
from .model import Block, Fit, Hyper, combine, fit, make_block

LAMBDAS = np.array([250, 500, 1000, 2000, 3000, 4500, 6500, 9000, 13000, 20000, 40000.0])


# ------------------------------------------------------------- prediction ---

def predict(s: Season, rows, off: np.ndarray, deff: np.ndarray, fixed: np.ndarray) -> np.ndarray:
    """Expected points per possession; ratings in points per 100."""
    return s.fixed[rows] @ fixed + s.net(off, deff, rows) / 100


def score(s: Season, rows, pred, base) -> np.ndarray:
    """Per-game log-likelihood gain (nats) of ``pred`` over ``base``."""
    y = s.y[rows]
    sig2 = np.mean((y - base) ** 2)
    gain = ((y - base) ** 2 - (y - pred) ** 2) / (2 * sig2)
    return np.bincount(s.game[rows], weights=gain, minlength=len(s.games))


def summarise(per_game: dict[str, np.ndarray], reference: str) -> pd.DataFrame:
    """Total gain per method with clustered SEs, and paired gaps to a reference."""
    out = []
    ref = per_game[reference]
    for name, g in per_game.items():
        d = g - ref
        out.append({"method": name, "nats": g.sum(), "se": g.std() * np.sqrt(len(g)),
                    "vs_" + reference: d.sum(), "se_gap": d.std() * np.sqrt(len(d))})
    return pd.DataFrame(out).sort_values("nats", ascending=False, ignore_index=True)


# -------------------------------------------------------------- baselines ---

def ridge(A, b, lam_o: float, lam_d: float | None = None, prior=None) -> np.ndarray:
    """Classic RAPM from moments; nuisance effects unpenalised."""
    f = len(FIXED)
    p = (len(b) - f) // 2
    pen = np.r_[np.full(p, lam_o), np.full(p, lam_d or lam_o), np.full(f, 1e-6)]
    rhs = b if prior is None else b + pen * prior
    return np.linalg.solve(A + np.diag(pen), rhs)


def cv_lambda(fold_m: list, lambdas=LAMBDAS) -> float:
    """Ridge strength by K-fold cross-validation, entirely from moments."""
    tot = fold_m[0]
    for m in fold_m[1:]:
        tot = tot + m
    sse = np.zeros(len(lambdas))
    for m in fold_m:
        A, b = tot.A - m.A, tot.b - m.b
        for i, lam in enumerate(lambdas):
            w = ridge(A, b, lam)
            sse[i] += m.yy - 2 * w @ m.b + w @ m.A @ w
    return float(lambdas[sse.argmin()])


# ------------------------------------------------------------------ setup ---

@dataclass
class Prepared:
    seasons: list[Season]
    folds: list[list]            # moments per season per fold
    first: dict[int, int]        # player id -> first season (end year)
    history: PlayerHistory
    tracking: bool = True        # use tracking and hustle stats where they exist
    aging: bool = False          # one age curve for everybody; only forecasts want it

    def feature(self, t: int, drop=(), usable=None, carry: float = CARRY) -> np.ndarray:
        """Box features for season ``t`` from all games except the dropped folds."""
        keep = [k for k in range(N_FOLDS) if k not in drop]
        return features(self.history, t, keep, self.seasons[t].pids, usable, carry,
                        self.tracking, self.aging)


def _end(s: Season) -> int:
    return int(s.season[:4]) + 1


def prepare(seasons: list[Season], first: dict[int, int], bio: pd.DataFrame,
            tracking=None) -> Prepared:
    folds = [[moments(s, np.flatnonzero(s.fold == k)) for k in range(N_FOLDS)] for s in seasons]
    hist = build_history([s.box for s in seasons], [_end(s) for s in seasons], N_FOLDS, bio, first,
                         tracking)
    return Prepared(seasons, folds, first, hist)


def with_response(pr: Prepared, ys: list[np.ndarray], use=None) -> Prepared:
    """Same possessions, different outcome column. Reuses every X'X.

    ``use``: season indices that need it (others keep their real outcomes).
    """
    folds = []
    for t, (s, fm, y) in enumerate(zip(pr.seasons, pr.folds, ys)):
        if use is not None and t not in use:
            folds.append(fm)
            continue
        new = []
        for k, m in enumerate(fm):
            rows = np.flatnonzero(s.fold == k)
            yk = y[rows]
            new.append(Moments(m.A, np.r_[s.X(rows).T @ yk, s.fixed[rows].T @ yk],
                               float(yk @ yk), m.n))
        folds.append(new)
    return Prepared(pr.seasons, folds, pr.first, pr.history, pr.tracking)


# Prior variance of "how much he differs in the playoffs", relative to that of
# "how much he differs from his box score". Learned: likelihood is flat between
# 0.2 and 0.8, hidden playoff games prefer the low end.
PLAYOFF_SCALE = 0.2


# Good players gain in the playoffs beyond their regular rating: this much on
# offence and on defence, per point of total rating above average. Nothing
# happens to below-average players. Measured on hidden playoff games of thirty
# seasons. Deliberately a constant: letting the model learn it from the games
# it is fitted on doubled it, because a rating and the playoff possessions that
# helped produce it share the same luck.
PLAYOFF_LIFT = (0.065, 0.065)
PLAYOFF_LIFT_SE = (0.036, 0.036)


def edge(total: np.ndarray, playing_time: np.ndarray) -> np.ndarray:
    """Points per 100 by which each player beats the average player on the floor."""
    return np.maximum(total - np.average(total, weights=playing_time), 0.0)


def _without_margin(m: Moments) -> Moments:
    """Moments of the same data with the margin columns blanked out."""
    A, b = m.A.copy(), m.b.copy()
    for name in ("margin", "margin_late", "margin_playoffs"):
        i = FIXED.index(name) - len(FIXED)
        A[i, :] = A[:, i] = b[i] = 0.0
    return Moments(A, b, m.yy, m.n)


def blocks_for(pr: Prepared, box: bool = True, hold: int | None = None,
               idx: list[int] | None = None, carry: float = CARRY,
               margin: bool = True) -> list[Block]:
    """Model blocks on all games, or on all but one held-out fold.

    ``idx`` restricts both the seasons modelled and the seasons features may
    look at.
    """
    out = []
    for t in (idx if idx is not None else range(len(pr.seasons))):
        s, fm = pr.seasons[t], pr.folds[t]
        if not margin:
            fm = [_without_margin(m) for m in fm]
        ks = [k for k in range(N_FOLDS) if k != hold]
        m = fm[ks[0]]
        for k in ks[1:]:
            m = m + fm[k]
        ids = np.abs(s.pids)
        age = player_age(pr.history, t)[np.searchsorted(pr.history.pids, ids)]
        scale = np.where(s.pids < 0, PLAYOFF_SCALE, 1.0)
        if box:
            base = () if hold is None else (hold,)
            Z = pr.feature(t, base, idx, carry)
            fZ = [pr.feature(t, base + (k,), idx, carry) for k in ks]
            out.append(make_block(s.season, s.pids, m, Z, [fm[k] for k in ks], fZ, age, scale,
                                  np.r_[WEIGHT_SD, WEIGHT_SD]))
        else:
            out.append(make_block(s.season, s.pids, m, age=age, scale=scale))
    return out


def _nuisance(m: Moments, rhs: np.ndarray) -> np.ndarray:
    """Season-wide effects by least squares; a season without playoffs has an
    all-zero column, so the plain inverse may not exist."""
    return np.linalg.lstsq(m.A[-len(FIXED):, -len(FIXED):], rhs, rcond=None)[0]


def plain(s: Season, m: Moments) -> Moments:
    """The same data without playoff twins, for the classic methods."""
    p, n = len(s.pids), s.n_real
    i = np.r_[np.arange(n), p + np.arange(n), 2 * p + np.arange(len(FIXED))]
    return Moments(m.A[np.ix_(i, i)], m.b[i], m.yy, m.n)


def _pad(s: Season, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split classic coefficients into (off, def, fixed), zeros for twins."""
    n, extra = s.n_real, np.zeros(len(s.pids) - s.n_real)
    return np.r_[100 * w[:n], extra], np.r_[100 * w[n:2 * n], extra], w[2 * n:]


def _previous(pr: Prepared, t: int) -> np.ndarray:
    """Last season's plain RAPM, lined up with this season's columns."""
    s, q = pr.seasons[t], pr.seasons[t - 1]
    fm = [plain(q, m) for m in pr.folds[t - 1]]
    m = fm[0] + fm[1] + fm[2] + fm[3] + fm[4]
    w = ridge(m.A, m.b, cv_lambda(fm))
    n, p = q.n_real, s.n_real
    out = np.zeros(2 * p + len(FIXED))
    _, i, j = np.intersect1d(s.pids[:p], q.pids[:n], return_indices=True)
    out[i], out[p + i] = w[j], w[n + j]
    return out


SCORING_LOAD = ["fg2m", "fg2x", "fg3m", "fg3x", "ftm", "tov"]
# Points per 100 possessions per squared standard deviation of a lineup's
# scoring load, measured on hidden games by ``curvature.run``.
OVERLAP = -0.25


def overlap_shape(s: Season, Z: np.ndarray) -> np.ndarray:
    """How stacked (or starved) each possession's attack was with shot-takers.

    Sum the five players' appetite for shots, standardise over the season,
    square, centre. Zero on average; large for lineups full of high-usage
    scorers and for lineups with none.
    """
    load = sum(Z[:, FEATURES.index(n)] for n in SCORING_LOAD)
    v = load[s.off].sum(1)
    v = (v - v.mean()) / max(v.std(), 1e-9)
    return v * v - 1


def fit_model(pr: Prepared, hyper: Hyper, box: bool = True, luck: Luck | None = DEFENCE,
              overlap: float = OVERLAP, margin: bool = True, hold: int | None = None,
              idx: list[int] | None = None, want_cov: bool | str = False,
              carry: float = CARRY) -> Fit:
    """The full recipe.

    1. Work out what lineup overlap costs each possession and give it back.
    2. Rate offence on actual points.
    3. Rate defence with half of the opponents' three-point luck removed.

    A first pass finds out how good everyone is, because good players raise
    their game in the playoffs; the real fit then treats that lift as known, and
    a playoff twin only has to explain how a player differs from others like him.

    ``margin=False`` leaves out the correction for playing with a lead.
    """
    use = list(range(len(pr.seasons))) if idx is None else list(idx)
    lost = {}
    if overlap:
        drop = () if hold is None else (hold,)
        lost = {t: overlap / 100 * overlap_shape(pr.seasons[t], pr.feature(t, drop, idx, carry))
                for t in use}
    less = lambda t, y: y - lost[t] if t in lost else y

    base = pr
    if lost:
        base = with_response(pr, [less(t, s.y) for t, s in enumerate(pr.seasons)], use)
    # Phase one: how good is everyone? Phase two knows what that adds in playoffs.
    first = fit(blocks_for(base, box, hold, idx, carry, margin), hyper)
    star, boost = {}, {}
    for t in use:
        s = pr.seasons[t]
        n = s.n_real
        q = star[s.season] = edge(first.off[s.season][:n] + first.deff[s.season][:n],
                                     np.bincount(s.off.ravel(), minlength=n))
        gain = (PLAYOFF_LIFT[0] * q[s.off].sum(1) - PLAYOFF_LIFT[1] * q[s.deff].sum(1)) / 100
        boost[t] = np.where(s.playoffs, gain, 0.0)
    without = lambda t, y: less(t, y) - boost[t] if t in boost else y
    base = with_response(pr, [without(t, s.y) for t, s in enumerate(pr.seasons)], use)
    f = fit(blocks_for(base, box, hold, idx, carry, margin), hyper, want_cov=want_cov)
    if luck is not None:
        ys = [without(t, response(s, luck, hold)) if t in use else s.y
              for t, s in enumerate(pr.seasons)]
        g = fit(blocks_for(with_response(pr, ys, use), box, hold, idx, carry, margin), hyper,
                want_cov=bool(want_cov))
        # each fit has its own arbitrary zero: put the defence on the first one's
        for t in use:
            s = pr.seasons[t]
            w = np.bincount(s.deff.ravel(), minlength=len(s.pids))
            shift = np.average(f.deff[s.season] - g.deff[s.season], weights=w)
            shift = np.where(s.pids > 0, shift, 0.0)     # twins are differences already
            g.deff[s.season] = g.deff[s.season] + shift
            g.def_shift[s.season] = float(shift[0])
            if box:
                g.box_def[s.season] = g.box_def[s.season] + shift
        f = combine(f, g)
    for t in use:
        s = pr.seasons[t]
        has = s.twin >= 0
        f.off[s.season][s.twin[has]] += PLAYOFF_LIFT[0] * star[s.season][has]
        f.deff[s.season][s.twin[has]] += PLAYOFF_LIFT[1] * star[s.season][has]
    f.edge = star
    f.overlap = {pr.seasons[t].season: v for t, v in lost.items()}
    return f


def _records(pr: Prepared) -> dict[int, list[tuple[int, int, int]]]:
    """player -> [(season end, season index, twin column)] of his playoffs."""
    out: dict[int, list] = {}
    for i, s in enumerate(pr.seasons):
        for j in np.flatnonzero(s.twin >= 0):
            out.setdefault(int(s.pids[j]), []).append((_end(s), i, int(s.twin[j])))
    return out


def playoff_ratings(pr: Prepared, f: Fit) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """How good everybody is, or would be, in a playoff setting.

    His regular rating, plus the usual lift for someone that good, plus what his own
    playoff record adds. For someone who missed that season's playoffs the
    record comes from his nearest ones, faded by the years in between.
    """
    records, out = _records(pr), {}
    for s in pr.seasons:
        n, q = s.n_real, f.edge[s.season]
        o = f.off[s.season][:n] + PLAYOFF_LIFT[0] * q
        d = f.deff[s.season][:n] + PLAYOFF_LIFT[1] * q
        for j, p in enumerate(s.pids[:n]):
            seen = records.get(int(p))
            if seen:
                year, i, k = min(seen, key=lambda x: abs(x[0] - _end(s)))
                gap, z = abs(year - _end(s)), pr.seasons[i]
                then = f.edge[z.season][np.flatnonzero(z.twin == k)[0]]
                o[j] += f.hyper.rho_o ** gap * (f.off[z.season][k] - PLAYOFF_LIFT[0] * then)
                d[j] += f.hyper.rho_d ** gap * (f.deff[z.season][k] - PLAYOFF_LIFT[1] * then)
        out[s.season] = o, d
    return out


def playoff_results(pr: Prepared, f: Fit) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """What actually happened with each player on the floor in the playoffs.

    Net points per 100 possessions above what we would have expected of these
    ten players, and the standard error of that number. It belongs to the
    whole team with him out there, and most of it is luck, as the error shows.
    Expectation is regular-season level plus the usual lift: nobody's playoff
    record is used, since everyone's was learned from these same games.
    """
    out = {}
    for s in pr.seasons:
        n = s.n_real
        value, se = np.full(n, np.nan), np.full(n, np.nan)
        rows = np.flatnonzero(s.playoffs)
        if len(rows):
            off, deff = f.off[s.season].copy(), f.deff[s.season].copy()
            has = s.twin >= 0
            off[s.twin[has]] = PLAYOFF_LIFT[0] * f.edge[s.season][has]
            deff[s.twin[has]] = PLAYOFF_LIFT[1] * f.edge[s.season][has]
            r = 100 * (s.y[rows] - predict(s, rows, off, deff, f.fixed[s.season]))
            if f.overlap:
                r = r - 100 * f.overlap[s.season][rows]
            r = r - r.mean()
            each = np.repeat(r, 5)
            o, d = s.off[rows].ravel(), s.deff[rows].ravel()
            n_o, n_d = np.bincount(o, minlength=n), np.bincount(d, minlength=n)
            ok = (n_o > 0) & (n_d > 0)
            value[ok] = (np.bincount(o, each, n)[ok] / n_o[ok]
                         - np.bincount(d, each, n)[ok] / n_d[ok])
            se[ok] = r.std() * np.sqrt(1 / n_o[ok] + 1 / n_d[ok])
        out[s.season] = value, se
    return out


def uncertainty(pr: Prepared, f: Fit) -> dict[str, np.ndarray]:
    """Variances behind every way of mixing regular season and playoffs.

    Per season an array (3, 3, players): for offence, defence and total, the
    variance of the regular rating, its covariance with the playoff part, and
    the variance of the playoff part. With the playoffs weighted ``w`` (0 =
    regular season only, 1 = playoffs only) a rating's variance is

        regular + 2 w cov + w^2 playoff

    Ratings are relative to the average player on the floor, and the average
    is itself uncertain, so it is projected out.
    """
    records, out = _records(pr), {}
    S = f.hyper.cov() * PLAYOFF_SCALE * 1e4
    full = {s.season: f.cov[s.season] * 1e4 for s in pr.seasons}
    for s in pr.seasons:
        n, P, F = s.n_real, len(s.pids), full[s.season]
        w_o = np.bincount(s.off.ravel(), minlength=n) / s.off.size
        w_d = np.bincount(s.deff.ravel(), minlength=n) / s.deff.size
        # covariance of each centred regular rating with everything
        O = F[:n] - w_o @ F[:n]
        D = F[P:P + n] - w_d @ F[P:P + n]
        i = np.arange(n)
        v_o = O[i, i] - O[:, :n] @ w_o
        v_d = D[i, P + i] - D[:, P:P + n] @ w_d
        v_od = O[i, P + i] - O[:, P:P + n] @ w_d
        V = np.zeros((3, 3, n))
        V[:, 0] = v_o, v_d, v_o + v_d + 2 * v_od
        for j, p in enumerate(s.pids[:n]):
            seen = records.get(int(p))
            fade, late = np.zeros(2), np.zeros((2, 2))
            if s.twin[j] >= 0:
                k = s.twin[j]
                c = np.array([[O[j, k], O[j, P + k]], [D[j, k], D[j, P + k]]])
                V[:, 1, j] = c[0, 0], c[1, 1], c.sum()
            if seen:
                year, t, k = min(seen, key=lambda x: abs(x[0] - _end(s)))
                gap, z = abs(year - _end(s)), pr.seasons[t]
                fade = np.array([f.hyper.rho_o, f.hyper.rho_d]) ** gap
                Q, G = len(z.pids), full[z.season]
                late = G[np.ix_([k, Q + k], [k, Q + k])]
            R = np.outer(fade, fade)
            v = R * late + (1 - R) * S
            V[:, 2, j] = v[0, 0], v[1, 1], v.sum()
        boost = np.outer(np.square(PLAYOFF_LIFT_SE), np.square(f.edge[s.season]))
        V[0, 2] += boost[0]
        V[1, 2] += boost[1]
        V[2, 2] += boost.sum(0)
        out[s.season] = V
    return out


# ------------------------------------------------------------------ tests ---

def holdout(pr: Prepared, variants: dict[str, dict], seasons_scored: list[int] | None = None,
            folds=range(N_FOLDS), log=None) -> dict[str, np.ndarray]:
    """Per-game gains for each variant over the given held-out folds.

    A variant is ``{"hyper": Hyper, "box": bool}`` for the dynamic model, or
    ``{"ridge": "plain" | "two-phase"}`` for the classic single-season fits.
    """
    idx = seasons_scored if seasons_scored is not None else list(range(len(pr.seasons)))
    gains = {v: [np.zeros(len(pr.seasons[t].games)) for t in idx] for v in variants}
    for k in folds:
        for name, v in variants.items():
            if "ridge" not in v:
                f = fit_model(pr, v["hyper"], v.get("box", True), v.get("luck", DEFENCE),
                              v.get("overlap", OVERLAP), hold=k)
            for j, t in enumerate(idx):
                s = pr.seasons[t]
                rows = np.flatnonzero(s.fold == k)
                fm = [m for q, m in enumerate(pr.folds[t]) if q != k]
                m = fm[0] + fm[1] + fm[2] + fm[3]
                fx = _nuisance(m, m.b[-len(FIXED):])
                base = s.fixed[rows] @ fx
                if "ridge" in v:
                    p = s.n_real
                    flat = [plain(s, x) for x in fm]
                    m = plain(s, m)
                    lam = v.get("lam") or cv_lambda(flat)
                    w = ridge(m.A, m.b, lam)
                    if v["ridge"] == "two-phase":
                        pri = np.r_[w[:2 * p], np.zeros(len(FIXED))] * v.get("scale", 1.0)
                        w = ridge(m.A, m.b, lam, prior=pri)
                    elif v["ridge"] == "last-season" and t > 0:
                        w = ridge(m.A, m.b, lam, prior=v["scale"] * _previous(pr, t))
                    pred = predict(s, rows, *_pad(s, w))
                elif v.get("part") == "box":
                    pred = predict(s, rows, f.box_off[s.season], f.box_def[s.season],
                                   f.fixed[s.season])
                    # box-only predictions need their own nuisance fit
                    r = m.b[-len(FIXED):] - m.A[-len(FIXED):, :2 * len(s.pids)] @ np.r_[
                        f.box_off[s.season], f.box_def[s.season]] / 100
                    fx2 = _nuisance(m, r)
                    pred = pred + s.fixed[rows] @ (fx2 - f.fixed[s.season])
                else:
                    pred = predict(s, rows, f.off[s.season], f.deff[s.season], f.fixed[s.season])
                if "ridge" not in v and f.overlap:
                    pred = pred + f.overlap[s.season][rows]
                gains[name][j] += score(s, rows, pred, base)
            if log:
                log(f"fold {k} {name}: {sum(g.sum() for g in gains[name]):.0f}")
    return {v: np.concatenate(g) for v, g in gains.items()}


def project(pr: Prepared, f: Fit, t: int, past: list[int], hyper: Hyper, max_gap: int = 4,
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ratings for season ``t`` from a fit that only saw ``past`` seasons.

    Box part: past stats at the new age. Lineup part: last known deviation,
    decayed by rho per year. Returns (offence, defence, is known).
    """
    pids = pr.seasons[t].pids
    n = len(pids)
    uo, ud, known = np.zeros(n), np.zeros(n), np.zeros(n, bool)
    played = np.full(n, 1e-9)
    box = f.beta is not None
    for i in reversed(past):
        s = pr.seasons[i]
        have = f.pids.get(s.season)
        gap = _end(pr.seasons[t]) - _end(s)
        if gap > max_gap or have is None:
            break
        _, a, b = np.intersect1d(pids, have, return_indices=True)
        new = ~known[a]
        a, b = a[new], b[new]
        bo = f.box_off[s.season][b] if box else 0.0
        bd = f.box_def[s.season][b] if box else 0.0
        if f.edge:       # the lift is re-applied below, at this year's level
            gained = np.zeros(len(have))
            has = s.twin >= 0
            gained[s.twin[has]] = f.edge[s.season][has]
            bo, bd = bo + PLAYOFF_LIFT[0] * gained[b], bd + PLAYOFF_LIFT[1] * gained[b]
        uo[a] = hyper.rho_o ** gap * (f.off[s.season][b] - bo)
        ud[a] = hyper.rho_d ** gap * (f.deff[s.season][b] - bd)
        known[a] = True
        played[a] += np.bincount(s.off.ravel(), minlength=len(s.pids))[b]
    if box:
        Z = features(pr.history, t, list(range(N_FOLDS)), pids, past, tracking=pr.tracking,
                     aging=pr.aging)
        k = Z.shape[1]
        uo, ud = uo + 100 * Z @ f.beta[:k], ud + 100 * Z @ f.beta_def[k:]
        ud[pids > 0] += f.def_shift.get(pr.seasons[past[-1]].season, 0.0)
    s = pr.seasons[t]
    n = s.n_real
    if f.edge and len(pids) > n:
        q = edge(uo[:n] + ud[:n], played[:n])
        has = s.twin >= 0
        uo[s.twin[has]] += PLAYOFF_LIFT[0] * q[has]
        ud[s.twin[has]] += PLAYOFF_LIFT[1] * q[has]
    return uo, ud, known


def rookie_level(pr: Prepared, f: Fit, past: list[int]) -> tuple[float, float]:
    """Average rating (possession-weighted) of players in their first season.

    Everybody in the first season on record looks like a newcomer, so that
    season says nothing about real ones.
    """
    num, den = np.zeros(2), 0.0
    earliest = min(pr.first.values())
    for i in past:
        s = pr.seasons[i]
        if _end(s) == earliest:
            continue
        w = np.bincount(s.off.ravel(), minlength=len(f.pids[s.season])).astype(float)
        w *= np.array([pr.first.get(int(p)) == _end(s) for p in f.pids[s.season]])
        num += [w @ f.off[s.season], w @ f.deff[s.season]]
        den += w.sum()
    return tuple(num / den) if den else (0.0, 0.0)


def pooled_ridge(pr: Prepared, idx: list[int]) -> Fit:
    """Plain RAPM on several seasons at once, one rating per player."""
    pool = [pr.seasons[i] for i in idx]
    ids = np.unique(np.concatenate([s.pids[:s.n_real] for s in pool]))
    f0, p = len(FIXED), len(ids)
    fold_m = []
    for k in range(N_FOLDS):
        A, b, yy, n = np.zeros((2 * p + f0,) * 2), np.zeros(2 * p + f0), 0.0, 0
        for i, s in zip(idx, pool):
            m = plain(s, pr.folds[i][k])
            c = np.searchsorted(ids, s.pids[:s.n_real])
            w = np.r_[c, p + c, 2 * p + np.arange(f0)]
            A[np.ix_(w, w)] += m.A
            b[w] += m.b
            yy, n = yy + m.yy, n + m.n
        fold_m.append(Moments(A, b, yy, n))
    tot = fold_m[0]
    for m in fold_m[1:]:
        tot = tot + m
    w = 100 * ridge(tot.A, tot.b, cv_lambda(fold_m))
    at = {s.season: np.searchsorted(ids, s.pids[:s.n_real]) for s in pool}
    return Fit(Hyper(rho_o=1.0, rho_d=1.0), [s.season for s in pool],
               {s.season: s.pids[:s.n_real] for s in pool},
               {s: w[:p][c] for s, c in at.items()}, {s: w[p:2 * p][c] for s, c in at.items()}, {})


def forecast(pr: Prepared, hyper: Hyper, hyper_no_box: Hyper, window: int = 8,
             min_history: int = 5, extra=None, log=None,
             ) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """Predict each season from the ones before it.

    Ratings, box weights and rookie level come from earlier seasons only.
    Season-wide nuisance effects are refitted for every method.
    ``extra(t)`` may return more {name: (off, def, known)} to compare.
    """
    pr = replace(pr, aging=True)
    gains: dict[str, list] = {}
    detail = []
    for t in range(min_history, len(pr.seasons)):
        target = pr.seasons[t]
        past = list(range(max(0, t - window), t))
        fits = {
            "new model": (fit_model(pr, hyper, idx=past), hyper),
            "new model, no box": (fit_model(pr, hyper_no_box, box=False, idx=past), hyper_no_box),
            "plain RAPM, last season": (pooled_ridge(pr, past[-1:]), None),
            "plain RAPM, last 3 seasons": (pooled_ridge(pr, past[-3:]), None),
        }
        cands = {}
        for name, (f, h) in fits.items():
            o, d, known = project(pr, f, t, past, h or f.hyper)
            ro, rd = rookie_level(pr, f, past if h else past[-3 if "3" in name else -1:])
            fill = ~known & (target.pids > 0)
            cands[name] = np.where(fill, ro, o), np.where(fill, rd, d)
        for name, (o, d) in (extra(t) if extra else {}).items():
            cands[name] = o, d

        F, y = target.fixed, target.y
        P = np.linalg.pinv(F)
        base = F @ (P @ y)
        rows = np.arange(target.n)
        for name, (o, d) in cands.items():
            x = target.net(o, d) / 100
            if name in fits and fits[name][1] is not None:
                x = x + OVERLAP / 100 * overlap_shape(
                    target, features(pr.history, t, list(range(N_FOLDS)), target.pids, past,
                                     tracking=pr.tracking, aging=True))
            xr = x - F @ (P @ x)
            g = score(target, rows, base + xr, base)
            gains.setdefault(name, []).append(g)
            slope = float(xr @ (y - base) / (xr @ xr))
            best = score(target, rows, base + slope * xr, base)
            detail.append({"season": target.season, "method": name, "nats": g.sum(),
                           "slope": slope, "nats_rescaled": best.sum()})
        if log:
            log(f"{target.season}: " + ", ".join(
                f"{d['method']} {d['nats']:.0f}" for d in detail[-len(cands):]))
    return {k: np.concatenate(v) for k, v in gains.items()}, pd.DataFrame(detail)


def run_evaluation(data_dir, seasons: list[str], version: str, quick: bool = False) -> None:
    """The comparison printed by ``fablerapm evaluate``."""
    from .ratings import LEARNED, LEARNED_NO_BOX, VERSIONS, load_prepared

    pr = load_prepared(data_dir, seasons, VERSIONS[version])
    variants = {
        "plain RAPM": {"ridge": "plain"},
        "last season as prior": {"ridge": "last-season", "scale": 0.7},
        "box score only": {"hyper": LEARNED, "part": "box"},
        "new model, no box": {"hyper": LEARNED_NO_BOX, "box": False},
        "new model": {"hyper": LEARNED},
    }
    print("Hidden games: fit on 4/5 of every season, predict the rest")
    g = holdout(pr, variants, folds=range(2 if quick else N_FOLDS), log=print)
    print(summarise(g, "plain RAPM").to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    if quick or len(pr.seasons) < 7:
        return
    print("\nNext season: fit on the past only, predict every possession of the year after")
    g, d = forecast(pr, LEARNED, LEARNED_NO_BOX, log=print)
    print(summarise(g, "plain RAPM, last season")
          .to_string(index=False, float_format=lambda v: f"{v:.1f}"))
