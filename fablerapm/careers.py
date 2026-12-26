"""Career ratings: one line per player instead of one per season.

A career average is his season ratings weighted by how much he played, which
under the model is already the best estimate there is: the seasons were fitted
together, not one at a time. What does need care is the +/-. A player's seasons
share a prior, box weights and each other's evidence, so their errors move
together and do not average out the way independent ones would. The exact
covariance between every pair of his seasons is worked out here.

Five questions, five numbers:

    average    how good was he, per 100 possessions, over everything he played?
    peak       the same in his single best season
    row        the same over his best five years in a row
    any        the same over his five best seasons, wherever they fall
    wins       how much was it all worth, compared with giving those minutes
               to the ninth or tenth man of an average team?
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import season_end_year
from .dataset import Season
from .evaluate import PLAYOFF_SCALE, PLAYOFF_LIFT, PLAYOFF_LIFT_SE, Prepared, playoff_ratings
from .model import Fit

# Measured on 1996-97..2025-26. Players 240th to 300th in playing time, the
# ninth and tenth men, average -1.7 on offence and -0.1 on defence. A team
# wins 3.1% more often per point of margin.
REPLACEMENT = (-1.75, -0.25)
POINTS_PER_WIN = 32.0
PEAK_YEARS = 5
MIN_SEASON = 1000           # possessions, for a season to count towards somebody's best
SPANS = ("career", "peak", "row", "any")
MIN_CAREER = 5000           # possessions, to be listed
METRICS = ("orapm", "drapm", "rapm")
FULL_COLUMNS = ["games", "poss", "po_games", "po_poss", "left_early"]     # of full_games
FULL_NAMES = ["full_games", "full_poss", "full_playoff_games", "full_playoff_poss", "left_early"]


@dataclass
class Span:
    """Which seasons count, and for how much. One row per player."""

    pids: np.ndarray
    n: np.ndarray            # (players, seasons) regular-season possessions
    m: np.ndarray            # playoff possessions
    index: list[np.ndarray]  # per season: column of each real player here, in pids order

    def weights(self) -> tuple[np.ndarray, np.ndarray]:
        """Regular and playoff weights, each summing to one.

        Someone with no playoffs gets his regular weights there: his playoff
        level is then an estimate for the years he played.
        """
        share = lambda x: x / np.maximum(x.sum(1, keepdims=True), 1e-9)
        w = share(np.where(self.n.sum(1, keepdims=True) > 0, self.n, self.m))
        return w, np.where(self.m.sum(1, keepdims=True) > 0, share(self.m), w)


def possessions(pr: Prepared) -> Span:
    pids = np.unique(np.concatenate([s.pids[:s.n_real] for s in pr.seasons]))
    n, m, index = np.zeros((len(pids), len(pr.seasons))), np.zeros((len(pids), len(pr.seasons))), []
    for t, s in enumerate(pr.seasons):
        at = np.searchsorted(pids, s.pids[:s.n_real])
        count = lambda rows: (np.bincount(s.off[rows].ravel(), minlength=s.n_real)
                              + np.bincount(s.deff[rows].ravel(), minlength=s.n_real)) / 2
        n[at, t], m[at, t] = count(~s.playoffs), count(s.playoffs)
        index.append(at)
    return Span(pids, n, m, index)


def season_parts(pr: Prepared, f: Fit, span: Span) -> np.ndarray:
    """(players, seasons, 4): offence, defence, and what the playoffs add to each."""
    out = np.zeros((len(span.pids), len(pr.seasons), 4))
    extra = playoff_ratings(pr, f)
    for t, s in enumerate(pr.seasons):
        k, at = s.n_real, span.index[t]
        o, d = f.off[s.season][:k], f.deff[s.season][:k]
        lo = np.average(o, weights=np.bincount(s.off.ravel(), minlength=k))
        ld = np.average(d, weights=np.bincount(s.deff.ravel(), minlength=k))
        out[at, t] = np.column_stack([o - lo, d - ld, extra[s.season][0] - o,
                                      extra[s.season][1] - d])
    return out


def _real_seasons(span: Span, parts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Which seasons can be somebody's best, and how good each one was.

    Those with a decent sample, or his fullest if he never had one.
    Ratings are already shrunk and tied to the years around
    them, so the highest ones are a fair estimate of his best level, not a list
    of his luckiest seasons.
    """
    played = span.n + span.m
    real = (played >= np.minimum(MIN_SEASON, played.max(1, keepdims=True))) & (played > 0)
    return real, parts[:, :, 0] + parts[:, :, 1]


def _only(span: Span, chosen: np.ndarray) -> Span:
    return Span(span.pids, span.n * chosen, span.m * chosen, span.index)


def best_span(span: Span, parts: np.ndarray, years: int = PEAK_YEARS) -> Span:
    """Each player's ``years`` highest-rated regular seasons, wherever they
    fall, or all his real seasons if he has fewer. (Averages are weighted by
    playing time, so now and then the best stretch in a row still comes out a
    hair better. Then that is the answer here too.)"""
    real, rating = _real_seasons(span, parts)
    order = np.where(real, rating, -np.inf)
    rank = np.argsort(np.argsort(-order, axis=1, kind="stable"), axis=1)
    chosen = (rank < years) & real
    row = row_span(span, parts, years)
    mean = lambda pick: (np.sum((span.n + span.m) * pick * rating, 1)
                         / np.sum((span.n + span.m) * pick, 1))
    in_row = row.n + row.m > 0
    return _only(span, np.where((mean(in_row) > mean(chosen))[:, None], in_row, chosen))


def row_span(span: Span, parts: np.ndarray, years: int = PEAK_YEARS) -> Span:
    """Each player's highest-rated ``years`` real seasons in a row. Seasons he
    missed, or mostly missed, are skipped."""
    real, rating = _real_seasons(span, parts)
    played = span.n + span.m
    chosen = np.zeros(real.shape, bool)
    for j in range(len(real)):
        seasons = np.flatnonzero(real[j])
        runs = [seasons[k:k + years] for k in range(max(1, len(seasons) - years + 1))]
        mean = [np.average(rating[j, r], weights=played[j, r]) for r in runs]
        chosen[j, runs[int(np.argmax(mean))]] = True
    return _only(span, chosen)


def all_spans(span: Span, parts: np.ndarray) -> list[Span]:
    """In the order of ``SPANS``."""
    return [span, best_span(span, parts, 1), row_span(span, parts), best_span(span, parts)]


def combine_seasons(span: Span, parts: np.ndarray) -> np.ndarray:
    """(players, 4): regular offence and defence, then what turns them into the
    playoff level: playoff form plus having been better or worse in the years
    he was in the playoffs."""
    w, v = span.weights()
    reg = np.einsum("pt,ptk->pk", w, parts[:, :, :2])
    po = np.einsum("pt,ptk->pk", v, parts[:, :, :2] + parts[:, :, 2:])
    return np.hstack([reg, po - reg])


def career_variances(pr: Prepared, f: Fit, spans: list[Span]) -> list[np.ndarray]:
    """For each span (3, 3, players), laid out like ``evaluate.uncertainty``:
    offence, defence, total x regular variance, covariance, playoff-part variance."""
    if f.links is None:
        raise ValueError("fit_model(..., want_cov='careers') is needed for career errors")
    P = len(spans[0].pids)
    # rows of ``a``: how one season's (O, D, twin O, twin D) enter the four
    # career numbers (regular O, regular D, playoff O, playoff D)
    W = [sp.weights() for sp in spans]
    total = [np.zeros((P, 4, 4)) for _ in spans]
    seasons = pr.seasons
    centre = []
    for s in seasons:
        k = s.n_real
        centre.append((np.bincount(s.off.ravel(), minlength=k) / s.off.size,
                       np.bincount(s.deff.ravel(), minlength=k) / s.deff.size))

    def take(t):
        s = seasons[t]
        q = len(s.pids)
        real = np.arange(s.n_real)
        ix = np.column_stack([real, q + real, s.twin, q + s.twin])
        return ix, s.twin >= 0

    ratio = f.links.ratio
    for t, u, C in f.links.pairs():
        s, z = seasons[t], seasons[u]
        both, a, b = np.intersect1d(s.pids[:s.n_real], z.pids[:z.n_real], return_indices=True)
        if not len(both):
            continue
        C = 1e4 * C * ratio[t][:, None] * ratio[u][None]
        q, r = len(s.pids), len(z.pids)
        # every rating is relative to its season's average, itself uncertain
        C[:s.n_real] -= centre[t][0] @ C[:s.n_real]
        C[q:q + s.n_real] -= centre[t][1] @ C[q:q + s.n_real]
        C[:, :z.n_real] -= (C[:, :z.n_real] @ centre[u][0])[:, None]
        C[:, r:r + z.n_real] -= (C[:, r:r + z.n_real] @ centre[u][1])[:, None]
        (ix, has), (jx, haz) = take(t), take(u)
        E = C[ix[a][:, :, None], jx[b][:, None, :]]            # (players, 4, 4)
        E[~has[a], 2:] = 0
        E[~haz[b], :, 2:] = 0
        at = np.searchsorted(spans[0].pids, both)
        for (w, v), out in zip(W, total):
            A, B = np.zeros((len(both), 4, 4)), np.zeros((len(both), 4, 4))
            for M, i in ((A, t), (B, u)):
                for x in (0, 1):
                    M[:, x, x] = w[at, i]
                    M[:, 2 + x, x] = M[:, 2 + x, 2 + x] = v[at, i]
            E2 = A @ E @ B.transpose(0, 2, 1)
            out[at] += E2 if t == u else E2 + E2.transpose(0, 2, 1)

    result = []
    S = np.diag(f.hyper.cov()) * PLAYOFF_SCALE * 1e4
    for sp, (w, v), T in zip(spans, W, total):
        star = np.zeros(P)
        for t, s in enumerate(seasons):
            star[sp.index[t]] += v[sp.index[t], t] * f.edge[s.season]
        never = sp.m.sum(1) == 0
        for x in (0, 1):
            T[:, 2 + x, 2 + x] += (PLAYOFF_LIFT_SE[x] * star) ** 2 + never * S[x]
        # from (regular, playoff) to (regular, difference)
        J = np.eye(4)
        J[2, 0] = J[3, 1] = -1
        T = J @ T @ J.T
        V = np.empty((3, 3, P))
        for i, c in enumerate(np.array([[1, 0], [0, 1], [1, 1]], float)):
            reg, dif = np.r_[c, 0, 0], np.r_[0, 0, c]
            V[i] = [np.einsum("a,pab,b->p", x, T, y)
                    for x, y in ((reg, reg), (reg, dif), (dif, dif))]
        result.append(V)
    return result


def full_games(s: Season) -> pd.DataFrame:
    """Games and possessions per real player, without games he left early.

    The feeds do not say why somebody left, so this goes by what an injury
    looks like: a regular (20 minutes or so a night) who was gone before the
    fourth quarter, never came back, and had played under half his usual
    possessions. A few ejections and benchings will be in there too. Blowouts
    are not: resting the fourth quarter still leaves well over half.

    Columns: games, poss (regular season), po_games, po_poss, left_early.
    """
    n = s.n_real
    key = np.concatenate([(s.game[:, None] * n + side).ravel() for side in (s.off, s.deff)])
    row = np.tile(np.repeat(np.arange(s.n), 5), 2)
    seen, at = np.unique(key, return_inverse=True)
    poss = np.bincount(at) / 2
    last = np.zeros(len(seen), int)
    np.maximum.at(last, at, row)
    g = pd.DataFrame({"game": seen // n, "j": seen % n, "poss": poss, "period": s.period[last]})
    each = g.groupby("j")["poss"]
    usual, count = each.transform("median"), each.transform("size")
    gone = ((g["poss"] < 0.5 * usual) & (g["period"] <= 3) & (usual >= 40) & (count >= 10))
    playoffs = (s.games["phase"] == "playoffs").to_numpy()[g["game"]]
    out = pd.DataFrame(index=np.arange(n))
    for name, pick in (("", ~playoffs), ("po_", playoffs)):
        kept = g[pick & ~gone].groupby("j")["poss"]
        out[name + "games"], out[name + "poss"] = kept.size(), kept.sum()
    out["left_early"] = gone.groupby(g["j"]).sum()
    return out.fillna(0)


def total_weights(n, m, games: str) -> tuple[np.ndarray, np.ndarray]:
    """Wins above replacement = a * regular rating + b * playoff difference + const."""
    unit = 1 / (100 * POINTS_PER_WIN)
    n, m = np.asarray(n) * unit, np.asarray(m) * unit
    return {"regular": (n, 0 * m), "playoffs": (m, m), "both": (n + m, m)}[games]


def career_table(pr: Prepared, f: Fit, names: dict[int, str], began: dict[int, int],
                 teams: pd.DataFrame) -> pd.DataFrame:
    """One row per player and ``span`` (see ``SPANS``)."""
    span = possessions(pr)
    parts = season_parts(pr, f, span)
    spans = all_spans(span, parts)
    frames = []
    label = np.array([s.season for s in pr.seasons])
    first_year = season_end_year(label[0])
    for kind, sp, V in zip(SPANS, spans, career_variances(pr, f, spans)):
        c = combine_seasons(sp, parts)
        played = sp.n + sp.m > 0
        first, last = played.argmax(1), played.shape[1] - 1 - played[:, ::-1].argmax(1)
        out = pd.DataFrame({
            "span": kind, "player_id": sp.pids,
            "player": [names.get(int(p), f"Player {p}") for p in sp.pids],
            "from": label[first], "to": label[last], "seasons": played.sum(1),
            "playoff_seasons": (sp.m > 0).sum(1),
            # part of his career is older than the data
            "cut_short": [began.get(int(p), 9999) < first_year for p in sp.pids],
            "poss": sp.n.sum(1), "playoff_poss": sp.m.sum(1),
        })
        po = c[:, :2] + c[:, 2:]
        for i, name in enumerate(METRICS):
            reg = c[:, :2].sum(1) if i == 2 else c[:, i]
            lev = po.sum(1) if i == 2 else po[:, i]
            out[name], out[f"playoff_{name}"] = reg, lev
            out[f"{name}_sd"] = np.sqrt(V[i, 0])
            out[f"playoff_{name}_sd"] = np.sqrt(V[i, 0] + 2 * V[i, 1] + V[i, 2])
            out[f"playoff_{name}_cov"] = V[i, 0] + V[i, 1]
        frames.append(out[sp.n.sum(1) + sp.m.sum(1) > 0])
    out = pd.concat(frames, ignore_index=True)
    full = np.zeros((len(span.pids), 5))
    for t, s in enumerate(pr.seasons):
        full[span.index[t]] += full_games(s)[FULL_COLUMNS].to_numpy()
    full = pd.DataFrame(full, columns=FULL_NAMES)
    out = out.merge(full.assign(player_id=span.pids), on="player_id", how="left")
    return out.merge(teams, on="player_id", how="left")


def wins(c: pd.DataFrame, games: str = "both", per_game: bool = False) -> pd.DataFrame:
    """Wins above replacement, as orapm/drapm/rapm columns with sds.

    Works on careers and on single seasons. ``per_game`` averages over the
    games he finished (``full_*`` columns, from ``full_games``).
    """
    pre = "full_" if per_game else ""
    a, b = total_weights(c[pre + "poss"], c[pre + "playoff_poss"], games)
    if per_game:
        count = {"regular": c["full_games"], "playoffs": c["full_playoff_games"],
                 "both": c["full_games"] + c["full_playoff_games"]}[games]
        count = count.where(count > 0)
        a, b = a / count, b / count
    out = c.copy()
    for i, name in enumerate(METRICS):
        reg, dif = c[name], c[f"playoff_{name}"] - c[name]
        v0 = c[f"{name}_sd"] ** 2
        v1 = c[f"playoff_{name}_cov"] - v0
        v2 = c[f"playoff_{name}_sd"] ** 2 - v0 - 2 * v1
        level = sum(REPLACEMENT) if i == 2 else REPLACEMENT[i]
        out[name] = a * (reg - level) + b * dif
        out[f"{name}_sd"] = np.sqrt(a ** 2 * v0 + 2 * a * b * v1 + b ** 2 * v2)
    return out
