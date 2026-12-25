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

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .boxprior import CARRY, FEATURES, PlayerHistory, build_history, features, player_age
from .dataset import FIXED, N_FOLDS, Moments, Season, moments
from .luck import DEFENCE, Luck, response
from .model import Block, Fit, Hyper, combine, fit, make_block

LAMBDAS = np.array([250, 500, 1000, 2000, 3000, 4500, 6500, 9000, 13000, 20000, 40000.0])


# ------------------------------------------------------------- prediction ---

def predict(s: Season, rows, off: np.ndarray, deff: np.ndarray, fixed: np.ndarray) -> np.ndarray:
    """Expected points per possession; ratings in points per 100."""
    return (s.fixed[rows] @ fixed
            + (off[s.off[rows]].sum(1) - deff[s.deff[rows]].sum(1)) / 100)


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

    def feature(self, t: int, drop=(), usable=None, carry: float = CARRY) -> np.ndarray:
        """Box features for season ``t`` from all games except the dropped folds."""
        keep = [k for k in range(N_FOLDS) if k not in drop]
        return features(self.history, t, keep, self.seasons[t].pids, usable, carry)


def _end(s: Season) -> int:
    return int(s.season[:4]) + 1


def prepare(seasons: list[Season], first: dict[int, int], bio: pd.DataFrame) -> Prepared:
    folds = [[moments(s, np.flatnonzero(s.fold == k)) for k in range(N_FOLDS)] for s in seasons]
    hist = build_history([s.box for s in seasons], [_end(s) for s in seasons], N_FOLDS, bio, first)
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
    return Prepared(pr.seasons, folds, pr.first, pr.history)


def _without_margin(m: Moments) -> Moments:
    """Moments of the same data with the margin columns blanked out."""
    A, b = m.A.copy(), m.b.copy()
    for name in ("margin", "margin_late"):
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
        age = player_age(pr.history, t)[np.searchsorted(pr.history.pids, s.pids)]
        if box:
            base = () if hold is None else (hold,)
            Z = pr.feature(t, base, idx, carry)
            fZ = [pr.feature(t, base + (k,), idx, carry) for k in ks]
            out.append(make_block(s.season, s.pids, m, Z, [fm[k] for k in ks], fZ, age))
        else:
            out.append(make_block(s.season, s.pids, m, age=age))
    return out


def _nuisance(m: Moments, rhs: np.ndarray) -> np.ndarray:
    """Season-wide effects by least squares; a season without playoffs has an
    all-zero column, so the plain inverse may not exist."""
    return np.linalg.lstsq(m.A[-len(FIXED):, -len(FIXED):], rhs, rcond=None)[0]


def _previous(pr: Prepared, t: int) -> np.ndarray:
    """Last season's plain RAPM, lined up with this season's columns."""
    s, q = pr.seasons[t], pr.seasons[t - 1]
    fm = pr.folds[t - 1]
    m = fm[0] + fm[1] + fm[2] + fm[3] + fm[4]
    w = ridge(m.A, m.b, cv_lambda(fm))
    n, p = len(q.pids), len(s.pids)
    out = np.zeros(2 * p + len(FIXED))
    _, i, j = np.intersect1d(s.pids, q.pids, return_indices=True)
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
    v = (v - v.mean()) / v.std()
    return v * v - 1


def fit_model(pr: Prepared, hyper: Hyper, box: bool = True, luck: Luck | None = DEFENCE,
              overlap: float = OVERLAP, margin: bool = True, hold: int | None = None,
              idx: list[int] | None = None, want_cov: bool = False,
              carry: float = CARRY) -> Fit:
    """The full recipe.

    1. Work out what lineup overlap costs each possession and give it back.
    2. Rate offence on actual points.
    3. Rate defence with half of the opponents' three-point luck removed.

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
    f = fit(blocks_for(base, box, hold, idx, carry, margin), hyper, want_cov=want_cov)
    if luck is not None:
        ys = [less(t, response(s, luck, hold)) if t in use else s.y
              for t, s in enumerate(pr.seasons)]
        g = fit(blocks_for(with_response(pr, ys, use), box, hold, idx, carry, margin), hyper,
                want_cov=want_cov)
        # each fit has its own arbitrary zero: put the defence on the first one's
        for t in use:
            s = pr.seasons[t]
            w = np.bincount(s.deff.ravel(), minlength=len(s.pids))
            shift = np.average(f.deff[s.season] - g.deff[s.season], weights=w)
            g.deff[s.season] = g.deff[s.season] + shift
            g.def_shift[s.season] = float(shift)
            if box:
                g.box_def[s.season] = g.box_def[s.season] + shift
        f = combine(f, g)
    f.overlap = {pr.seasons[t].season: v for t, v in lost.items()}
    return f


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
                    p = len(s.pids)
                    lam = v.get("lam") or cv_lambda(fm)
                    w = ridge(m.A, m.b, lam)
                    if v["ridge"] == "two-phase":
                        pri = np.r_[w[:2 * p], np.zeros(len(FIXED))] * v.get("scale", 1.0)
                        w = ridge(m.A, m.b, lam, prior=pri)
                    elif v["ridge"] == "last-season" and t > 0:
                        w = ridge(m.A, m.b, lam, prior=v["scale"] * _previous(pr, t))
                    pred = predict(s, rows, 100 * w[:p], 100 * w[p:2 * p], w[2 * p:])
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
    box = f.beta is not None
    for i in reversed(past):
        s = pr.seasons[i]
        gap = _end(pr.seasons[t]) - _end(s)
        if gap > max_gap or s.season not in f.pids:
            break
        _, a, b = np.intersect1d(pids, s.pids, return_indices=True)
        new = ~known[a]
        a, b = a[new], b[new]
        bo = f.box_off[s.season][b] if box else 0.0
        bd = f.box_def[s.season][b] if box else 0.0
        uo[a] = hyper.rho_o ** gap * (f.off[s.season][b] - bo)
        ud[a] = hyper.rho_d ** gap * (f.deff[s.season][b] - bd)
        known[a] = True
    if box:
        Z = features(pr.history, t, list(range(N_FOLDS)), pids, past)
        k = Z.shape[1]
        uo, ud = uo + 100 * Z @ f.beta[:k], ud + 100 * Z @ f.beta_def[k:]
        ud += f.def_shift.get(pr.seasons[past[-1]].season, 0.0)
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
        w = np.bincount(s.off.ravel(), minlength=len(s.pids)).astype(float)
        w *= np.array([pr.first.get(int(p)) == _end(s) for p in s.pids])
        num += [w @ f.off[s.season], w @ f.deff[s.season]]
        den += w.sum()
    return tuple(num / den) if den else (0.0, 0.0)


def pooled_ridge(pr: Prepared, idx: list[int]) -> Fit:
    """Plain RAPM on several seasons at once, one rating per player."""
    pool = [pr.seasons[i] for i in idx]
    ids = np.unique(np.concatenate([s.pids for s in pool]))
    f0, p = len(FIXED), len(ids)
    fold_m = []
    for k in range(N_FOLDS):
        A, b, yy, n = np.zeros((2 * p + f0,) * 2), np.zeros(2 * p + f0), 0.0, 0
        for i, s in zip(idx, pool):
            m = pr.folds[i][k]
            c = np.searchsorted(ids, s.pids)
            w = np.r_[c, p + c, 2 * p + np.arange(f0)]
            A[np.ix_(w, w)] += m.A
            b[w] += m.b
            yy, n = yy + m.yy, n + m.n
        fold_m.append(Moments(A, b, yy, n))
    tot = fold_m[0]
    for m in fold_m[1:]:
        tot = tot + m
    w = 100 * ridge(tot.A, tot.b, cv_lambda(fold_m))
    at = {s.season: np.searchsorted(ids, s.pids) for s in pool}
    return Fit(Hyper(rho_o=1.0, rho_d=1.0), [s.season for s in pool],
               {s.season: s.pids for s in pool},
               {s: w[:p][c] for s, c in at.items()}, {s: w[p:2 * p][c] for s, c in at.items()}, {})


def forecast(pr: Prepared, hyper: Hyper, hyper_no_box: Hyper, window: int = 8,
             min_history: int = 5, extra=None, log=None,
             ) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """Predict each season from the ones before it.

    Ratings, box weights and rookie level come from earlier seasons only.
    Season-wide nuisance effects are refitted for every method.
    ``extra(t)`` may return more {name: (off, def, known)} to compare.
    """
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
            cands[name] = np.where(known, o, ro), np.where(known, d, rd)
        for name, (o, d) in (extra(t) if extra else {}).items():
            cands[name] = o, d

        F, y = target.fixed, target.y
        P = np.linalg.pinv(F)
        base = F @ (P @ y)
        rows = np.arange(target.n)
        for name, (o, d) in cands.items():
            x = (o[target.off].sum(1) - d[target.deff].sum(1)) / 100
            if name in fits and fits[name][1] is not None:
                x = x + OVERLAP / 100 * overlap_shape(
                    target, features(pr.history, t, list(range(N_FOLDS)), target.pids, past))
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


def run_evaluation(data_dir, seasons: list[str], quick: bool = False) -> None:
    """The comparison printed by ``fablerapm evaluate``."""
    from .ratings import LEARNED, LEARNED_NO_BOX, load_prepared

    pr = load_prepared(data_dir, seasons)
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
