"""Career numbers and, above all, their error bars."""

import numpy as np
import pandas as pd
import pytest

from fablerapm import careers as ca
from fablerapm.evaluate import PLAYOFF_SCALE, PLAYOFF_LIFT_SE, fit_model, uncertainty
from fablerapm.model import Hyper

from test_playoffs import league  # noqa: F401  (three made-up seasons with playoffs)

H = Hyper(4, 5, 0.3, 0.9, 0.8)


@pytest.fixture(scope="module")
def fitted(league):  # noqa: F811
    pr = league[0]
    return pr, fit_model(pr, H, overlap=0.0, luck=None, want_cov="careers")


def test_one_season_reproduces_the_season_errors(fitted):
    pr, f = fitted
    span = ca.possessions(pr)
    only = np.zeros(len(pr.seasons))
    only[1] = 1
    s = pr.seasons[1]
    V = ca.career_variances(pr, f, [ca.Span(span.pids, span.n * only, span.m * only, span.index)])
    U = uncertainty(pr, f)[s.season]
    j = np.flatnonzero(s.twin >= 0)
    np.testing.assert_allclose(V[0][:, :, span.index[1][j]], U[:, :, j], rtol=1e-6)


def test_career_errors_match_a_direct_solve(fitted):
    """The recursion over season pairs against one linear solve per question."""
    pr, f = fitted
    span = ca.possessions(pr)
    V = ca.career_variances(pr, f, [span])[0]
    w, v = span.weights()
    L = f.links
    for j in (0, 11, 30):
        for metric, signs in ((0, (1, 0)), (1, (0, 1)), (2, (1, 1))):
            for playoffs in (False, True):
                use = v if playoffs else w
                rhs, slope, star = [], 0.0, 0.0
                for t, s in enumerate(pr.seasons):
                    n, P = s.n_real, len(s.pids)
                    k = int(np.flatnonzero(span.index[t] == j)[0])
                    a = np.zeros(2 * P)
                    for x, (side, lineups) in enumerate(((0, s.off), (P, s.deff))):
                        a[side + k] += signs[x]
                        a[side:side + n] -= signs[x] * np.bincount(
                            lineups.ravel(), minlength=n) / lineups.size
                        if playoffs:
                            a[side + s.twin[k]] += signs[x]
                    a *= use[j, t]
                    r = np.zeros(L.covs[t].shape[0])
                    r[L.at[t]] = a
                    rhs.append(r)
                    slope = slope + a @ L.slopes[t]
                    star += v[j, t] * f.edge[s.season][k]
                x = L.sv.solve(rhs)
                truth = 1e4 * (sum(a @ b for a, b in zip(rhs, x)) + slope @ L.Hi @ slope)
                got = V[metric, 0, j]
                if playoffs:
                    got = V[metric, 0, j] + 2 * V[metric, 1, j] + V[metric, 2, j]
                    truth += sum((c * se * star) ** 2 for c, se in zip(signs, PLAYOFF_LIFT_SE))
                assert got == pytest.approx(truth, rel=1e-6)


def test_errors_shrink_with_a_career_but_not_like_independent_ones(fitted):
    pr, f = fitted
    span = ca.possessions(pr)
    V = ca.career_variances(pr, f, [span])[0]
    w = span.weights()[0]
    U = uncertainty(pr, f)
    each = np.zeros_like(w)
    for t, s in enumerate(pr.seasons):
        each[span.index[t], t] = U[s.season][2, 0]
    regulars = (span.n > 0).all(1)
    career = V[2, 0][regulars]
    assert (career < (w * each).sum(1)[regulars]).all()
    assert (career > (w ** 2 * each).sum(1)[regulars]).all()


def test_no_playoffs_means_an_estimate_with_its_own_doubt(fitted):
    pr, f = fitted
    span = ca.possessions(pr)
    never = ca.Span(span.pids, span.n, span.m * 0, span.index)
    V = ca.career_variances(pr, f, [never])[0]
    assert (V[:2, 2] >= 1e4 * PLAYOFF_SCALE * np.diag(H.cov())[:, None] * 0.999).all()


def test_table_wins_and_peak(fitted):
    pr, f = fitted
    span = ca.possessions(pr)
    parts = ca.season_parts(pr, f, span)
    two = ca.row_span(span, parts, years=2)
    assert ((two.n > 0).sum(1) <= 2).all()
    mean = lambda sp: ((sp.n + sp.m) * (parts[..., 0] + parts[..., 1])).sum(1) / (sp.n + sp.m).sum(1)
    for pick in ([1, 1, 0], [0, 1, 1]):
        other = ca.Span(span.pids, span.n * pick, span.m * pick, span.index)
        assert (mean(two) >= mean(other) - 1e-9).all()

    one = ca.best_span(span, parts, years=1)
    assert ((one.n + one.m > 0).sum(1) == 1).all()

    # any years: the highest-rated ones; a year he (mostly) missed is skipped
    free = ca.best_span(span, parts, years=2)
    assert ((free.n > 0).sum(1) == 2).all()
    rating = parts[..., 0] + parts[..., 1]
    mean = lambda sp: ((sp.n + sp.m) * rating).sum(1) / (sp.n + sp.m).sum(1)
    assert (mean(free) >= mean(two) - 1e-9).all()
    big = ca.Span(span.pids, span.n * 0 + 4000, span.m * 0, span.index)
    for sat_out in (0, 999 / 4000):
        few = ca.Span(big.pids, big.n * [1, sat_out, 1], big.m, big.index)
        for pick in (ca.row_span, ca.best_span):
            for years in (2, 5):
                assert ((pick(few, parts, years=years).n > 0) == [True, False, True]).all()
    small = ca.Span(big.pids, big.n * [0.1, 0.2, 0.1], big.m, big.index)   # his fullest
    assert ((ca.best_span(small, parts).n > 0) == [False, True, False]).all()

    ids = span.pids
    names = {int(p): f"P{p}" for p in ids}
    teams = pd.DataFrame({"player_id": ids, "team": "X", "teams": "X"})
    c = ca.career_table(pr, f, names, {int(ids[0]): 2010}, teams)
    whole = c[c["span"] == "career"].reset_index(drop=True)
    assert whole["cut_short"].tolist() == [True] + [False] * (len(ids) - 1)
    reg, po, both = (ca.wins(whole, g) for g in ("regular", "playoffs", "both"))
    np.testing.assert_allclose(reg["rapm"] + po["rapm"], both["rapm"], rtol=1e-9)
    np.testing.assert_allclose(
        reg["rapm"], (whole["rapm"] + 2) * whole["poss"] / 100 / ca.POINTS_PER_WIN)
    np.testing.assert_allclose(both["orapm"] + both["drapm"], both["rapm"], rtol=1e-9)
    # cannot be less certain than fully linked parts, nor more than opposed ones
    assert (both["rapm_sd"] <= reg["rapm_sd"] + po["rapm_sd"] + 1e-9).all()
    assert (both["rapm_sd"] >= abs(reg["rapm_sd"] - po["rapm_sd"]) - 1e-9).all()


def test_games_left_early_are_found():
    """Twelve games of 200 possessions; player 0 is a regular who gets hurt in
    game 3, sits out garbage time in game 5 and rests a quarter in game 7."""
    from types import SimpleNamespace
    per, games = 200, 12
    game = np.repeat(np.arange(games), per)
    clock = np.tile(np.arange(per), games)
    off = np.tile([0, 1, 2, 3, 4], (per * games, 1))
    deff = np.tile([5, 6, 7, 8, 9], (per * games, 1))
    odd = clock % 2 == 1
    off[odd], deff[odd] = deff[odd], off[odd].copy()
    out = np.zeros(len(game), bool)
    out |= (game == 3) & (clock > 40)                           # hurt in the first
    out |= (game == 5) & (clock > 150)                          # a blowout
    out |= (game == 7) & (clock > 50) & (clock < 170)           # long rest, came back
    for side in (off, deff):
        side[out[:, None] & (side == 0)] = 10                   # the substitute
    s = SimpleNamespace(n=len(game), n_real=11, game=game, off=off, deff=deff,
                        period=1 + clock // 50,
                        games=pd.DataFrame({"phase": ["regular"] * 10 + ["playoffs"] * 2}))
    g = ca.full_games(s)
    assert g.loc[0, ["games", "po_games", "left_early"]].tolist() == [9, 2, 1]
    assert 800 < g.loc[0, "poss"] < 860
    assert g.loc[1:9, "left_early"].sum() == 0 and (g.loc[1:9, "games"] == 10).all()
    assert g.loc[10, "left_early"] == 0                         # not a regular


def test_wins_per_game():
    c = pd.DataFrame({"poss": [3000.0], "playoff_poss": [600.0], "full_poss": [2900.0],
                      "full_games": [50], "full_playoff_poss": [560.0], "full_playoff_games": [8],
                      **{m: [v] for m, v in zip(ca.METRICS, (3.0, 1.0, 4.0))},
                      **{f"playoff_{m}": [v] for m, v in zip(ca.METRICS, (4.0, 1.0, 5.0))},
                      **{f"{p}{m}_sd": [1.0] for m in ca.METRICS for p in ("", "playoff_")},
                      **{f"playoff_{m}_cov": [1.0] for m in ca.METRICS}})
    get = lambda games, each: ca.wins(c, games, each)["rapm"].iloc[0]
    assert get("regular", False) == pytest.approx(3000 * 6 / 3200)
    assert get("both", False) == pytest.approx((3000 * 6 + 600 * 7) / 3200)
    assert get("regular", True) == pytest.approx(2900 * 6 / 3200 / 50)
    assert get("both", True) == pytest.approx((2900 * 6 + 560 * 7) / 3200 / 58)
    assert ca.wins(c, "regular", True)["rapm_sd"].iloc[0] == pytest.approx(2900 / 3200 / 50)
