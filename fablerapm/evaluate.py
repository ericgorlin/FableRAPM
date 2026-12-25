"""Honest comparisons: which way of rating players predicts unseen games?

Two tests, both scored on actual points per possession given who was on the
floor:

``holdout``   hide a random fifth of games in every season, fit on the rest,
              predict the hidden ones; repeat for all five fifths.
``forecast``  fit on seasons up to s, predict every possession of season
              s + 1 knowing only the lineups. No information from the future
              enters anywhere, box weights included.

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

from .boxprior import player_features
from .dataset import FIXED, N_FOLDS, Moments, Season, moments
from .model import Block, Fit, Hyper, fit, make_block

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

    def feature(self, s: Season, drop=()) -> np.ndarray:
        """Box features from all games except the dropped folds."""
        box = s.box[~s.box["fold"].isin(list(drop))] if drop else s.box
        n = int((~s.games["fold"].isin(list(drop))).sum())
        return player_features(box, s.pids, _end(s), self.first, n)


def _end(s: Season) -> int:
    return int(s.season[:4]) + 1


def prepare(seasons: list[Season], first: dict[int, int] | None = None) -> Prepared:
    if first is None:
        first = {}
        for s in seasons:
            for p in s.pids:
                first.setdefault(int(p), _end(s))
    folds = []
    for s in seasons:
        folds.append([moments(s, np.flatnonzero(s.fold == k)) for k in range(N_FOLDS)])
    return Prepared(seasons, folds, first)


def with_response(pr: Prepared, ys: list[np.ndarray]) -> Prepared:
    """Same possessions, different outcome column. Reuses every X'X."""
    folds = []
    for s, fm, y in zip(pr.seasons, pr.folds, ys):
        new = []
        for k, m in enumerate(fm):
            rows = np.flatnonzero(s.fold == k)
            yk = y[rows]
            new.append(Moments(m.A, np.r_[s.X(rows).T @ yk, s.fixed[rows].T @ yk],
                               float(yk @ yk), m.n))
        folds.append(new)
    return Prepared(pr.seasons, folds, pr.first)


def blocks_for(pr: Prepared, box: bool = True, hold: int | None = None,
               idx: list[int] | None = None) -> list[Block]:
    """Model blocks on all games, or on all but one held-out fold."""
    out = []
    for t in (idx if idx is not None else range(len(pr.seasons))):
        s, fm = pr.seasons[t], pr.folds[t]
        ks = [k for k in range(N_FOLDS) if k != hold]
        m = fm[ks[0]]
        for k in ks[1:]:
            m = m + fm[k]
        if box:
            base = () if hold is None else (hold,)
            Z = pr.feature(s, base)
            fZ = [pr.feature(s, base + (k,)) for k in ks]
            out.append(make_block(s.season, s.pids, m, Z, [fm[k] for k in ks], fZ))
        else:
            out.append(make_block(s.season, s.pids, m))
    return out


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


# ------------------------------------------------------------------ tests ---

def holdout(pr: Prepared, variants: dict[str, dict], seasons_scored: list[int] | None = None,
            log=None) -> dict[str, np.ndarray]:
    """Per-game gains for each variant, all five folds.

    A variant is ``{"hyper": Hyper, "box": bool}`` for the dynamic model, or
    ``{"ridge": "plain" | "two-phase"}`` for the classic single-season fits.
    """
    idx = seasons_scored if seasons_scored is not None else list(range(len(pr.seasons)))
    gains = {v: [np.zeros(len(pr.seasons[t].games)) for t in idx] for v in variants}
    for k in range(N_FOLDS):
        cache = {}
        for name, v in variants.items():
            if "ridge" not in v:
                key = v.get("box", True)
                if key not in cache:
                    cache[key] = blocks_for(pr, box=key, hold=k)
                f = fit(cache[key], v["hyper"])
            for j, t in enumerate(idx):
                s = pr.seasons[t]
                rows = np.flatnonzero(s.fold == k)
                fm = [m for q, m in enumerate(pr.folds[t]) if q != k]
                m = fm[0] + fm[1] + fm[2] + fm[3]
                fx = np.linalg.solve(m.A[-len(FIXED):, -len(FIXED):], m.b[-len(FIXED):])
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
                    fx2 = np.linalg.solve(m.A[-len(FIXED):, -len(FIXED):], r)
                    pred = pred + s.fixed[rows] @ (fx2 - f.fixed[s.season])
                else:
                    pred = predict(s, rows, f.off[s.season], f.deff[s.season], f.fixed[s.season])
                gains[name][j] += score(s, rows, pred, base)
            if log:
                log(f"fold {k} {name}: {sum(g.sum() for g in gains[name]):.0f}")
    return {v: np.concatenate(g) for v, g in gains.items()}


def carry_forward(f: Fit, last: str, pids: np.ndarray, hyper: Hyper, box: bool,
                  newcomer: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Ratings for next season's players from a fit that ends at ``last``."""
    out_o = np.full(len(pids), newcomer[0])
    out_d = np.full(len(pids), newcomer[1])
    todo = {int(p): i for i, p in enumerate(pids)}
    for back, season in enumerate(reversed(f.seasons)):
        for j, p in enumerate(f.pids[season]):
            i = todo.pop(int(p), None)
            if i is None:
                continue
            bo = f.box_off[season][j] if box else 0.0
            bd = f.box_def[season][j] if box else 0.0
            out_o[i] = bo + hyper.rho_o ** (back + 1) * (f.off[season][j] - bo)
            out_d[i] = bd + hyper.rho_d ** (back + 1) * (f.deff[season][j] - bd)
        if back >= 3:
            break
    return out_o, out_d


def _newcomer(f_off, f_def, seasons: list[Season], first: dict[int, int]) -> tuple[float, float]:
    """Average rating (possession-weighted) of players in their first season."""
    num, den = np.zeros(2), 0.0
    for s in seasons:
        w = np.bincount(s.off.ravel(), minlength=len(s.pids)).astype(float)
        new = np.array([first.get(int(p)) == _end(s) for p in s.pids])
        w = w * new
        num += [w @ f_off[s.season], w @ f_def[s.season]]
        den += w.sum()
    return tuple(num / den) if den else (0.0, 0.0)


def _centre(ratings: dict[str, np.ndarray], s: Season) -> dict:
    w = np.bincount(s.off.ravel(), minlength=len(s.pids)).astype(float)
    return ratings[s.season] - np.average(ratings[s.season], weights=w)


def forecast(pr: Prepared, hyper_box: Hyper, hyper_nobox: Hyper, window: int = 8,
             min_history: int = 5, log=None) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """Predict each season from the ones before it. Returns (per-game gains, detail)."""
    gains: dict[str, list] = {}
    detail = []
    for t in range(min_history, len(pr.seasons)):
        target = pr.seasons[t]
        past = list(range(max(0, t - window), t))
        ss = [pr.seasons[i] for i in past]
        last = ss[-1]
        cands = {}

        for name, box, h in (("dynamic + box", True, hyper_box),
                             ("dynamic, no box", False, hyper_nobox)):
            f = fit(blocks_for(pr, box=box, idx=past), h)
            for s in ss:
                do = f.off[s.season] - _centre(f.off, s)
                dd = f.deff[s.season] - _centre(f.deff, s)
                f.off[s.season], f.deff[s.season] = f.off[s.season] - do, f.deff[s.season] - dd
                if box:
                    f.box_off[s.season] = f.box_off[s.season] - do
                    f.box_def[s.season] = f.box_def[s.season] - dd
            new = _newcomer(f.off, f.deff, ss, pr.first)
            cands[name] = carry_forward(f, last.season, target.pids, h, box, new)
            if box:
                g = Fit(h, f.seasons, f.pids, f.box_off, f.box_def, {}, box_off=f.box_off,
                        box_def=f.box_def)
                cands["box only"] = carry_forward(g, last.season, target.pids, h, True, new)

        for name, span in (("ridge, last season", 1), ("ridge, last 3 seasons", 3)):
            o, d, den = {}, {}, {}
            pool = ss[-span:]
            ids = np.unique(np.concatenate([s.pids for s in pool]))
            f0, p = len(FIXED), len(ids)
            fold_m = []
            for k in range(N_FOLDS):
                A = np.zeros((2 * p + f0,) * 2)
                b = np.zeros(2 * p + f0)
                yy = n = 0
                for i, s in zip(past[-span:], pool):
                    m = pr.folds[i][k]
                    c = np.searchsorted(ids, s.pids)
                    w = np.r_[c, p + c, 2 * p + np.arange(f0)]
                    A[np.ix_(w, w)] += m.A
                    b[w] += m.b
                    yy, n = yy + m.yy, n + m.n
                fold_m.append(Moments(A, b, yy, n))
            tot = fold_m[0] + fold_m[1] + fold_m[2] + fold_m[3] + fold_m[4]
            w = 100 * ridge(tot.A, tot.b, cv_lambda(fold_m))
            fo = {s.season: w[:p][np.searchsorted(ids, s.pids)] for s in pool}
            fd = {s.season: w[p:2 * p][np.searchsorted(ids, s.pids)] for s in pool}
            new = _newcomer(fo, fd, pool, pr.first)
            pos = {int(q): i for i, q in enumerate(ids)}
            cands[name] = (np.array([w[pos[int(q)]] if int(q) in pos else new[0]
                                     for q in target.pids]),
                           np.array([w[p + pos[int(q)]] if int(q) in pos else new[1]
                                     for q in target.pids]))

        # nuisance effects of the target season are refitted for every method
        F, y = target.fixed, target.y
        P = np.linalg.pinv(F)
        base = F @ (P @ y)
        rows = np.arange(target.n)
        for name, (o, d) in cands.items():
            x = (o[target.off].sum(1) - d[target.deff].sum(1)) / 100
            xr = x - F @ (P @ x)
            slope = float(xr @ (y - base) / (xr @ xr))
            g = score(target, rows, base + xr, base)
            gains.setdefault(name, []).append(g)
            detail.append({"season": target.season, "method": name, "nats": g.sum(),
                           "slope": slope})
        if log:
            log(f"{target.season}: " + ", ".join(
                f"{d['method']} {d['nats']:.0f}" for d in detail[-len(cands):]))
    return {k: np.concatenate(v) for k, v in gains.items()}, pd.DataFrame(detail)
