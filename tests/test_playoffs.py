"""Playoff twins: the bookkeeping, and recovery of a known playoff effect."""

import numpy as np
import pandas as pd
import pytest

from fablerapm.boxprior import FEATURES, TRACKED, build_history, features
from fablerapm.dataset import FIXED, Season, fixed_effects, moments
from fablerapm.evaluate import (
    PLAYOFF_LIFT, fit_model, plain, playoff_ratings, playoff_results, predict,
    prepare, edge, uncertainty,
)
from fablerapm.model import Hyper

BOX = ["off_poss", "def_poss", "pts", "fg2a", "fg2m", "fg3a", "fg3m", "rima", "rimm", "fta",
       "ftm", "oreb", "dreb", "ast", "ast3", "astd", "stl", "blk", "tov", "pf", "ofd"]


def fake_season(rng, name, skill, widen, n_games=160, per=160):
    """Even games are regular season, every eighth is a playoff game in which
    all gaps between players are ``widen`` times larger."""
    pids = np.array(sorted(skill))
    p = len(pids)
    phase = np.where(np.arange(n_games) % 8 == 0, "playoffs", "regular")
    game = np.repeat(np.arange(n_games), per)
    n = len(game)
    ten = np.argsort(rng.random((n, p)), axis=1)[:, :10]
    off, deff = ten[:, :5], ten[:, 5:]
    po = (phase == "playoffs")[game]
    o = np.array([skill[q][0] for q in pids])
    d = np.array([skill[q][1] for q in pids])
    gap = o[off].sum(1) - d[deff].sum(1)
    y = 1.1 + gap * np.where(po, widen, 1.0) + 0.6 * rng.standard_normal(n)
    fold = np.arange(n_games) % 5
    twin = np.full(p, -1)
    act = np.unique(np.r_[off[po].ravel(), deff[po].ravel()])
    twin[act] = p + np.arange(len(act))
    box = pd.DataFrame(0, index=range(p), columns=BOX)
    box["off_poss"] = np.bincount(off.ravel(), minlength=p)
    box["def_poss"] = np.bincount(deff.ravel(), minlength=p)
    box = pd.concat([box.floordiv(5).assign(player_id=pids, fold=k) for k in range(5)],
                    ignore_index=True)
    home = rng.random(n) < 0.5
    zero = np.zeros(n)
    return Season(
        season=name, pids=np.r_[pids, -pids[act]], n_real=p, twin=twin, off=off, deff=deff, y=y,
        fixed=fixed_effects(home, po, zero, zero + 1, zero), fold=fold[game], game=game,
        games=pd.DataFrame({"game_id": [str(g) for g in range(n_games)], "phase": phase,
                            "home": np.arange(n_games) % 4,
                            "fold": fold}),
        home_off=home, margin=zero, period=zero.astype(int), start_sec=zero,
        off_team=zero.astype(int), box=box,
        shots=pd.DataFrame({"row": [0], "shooter": [1], "value": [3], "made": [True],
                            "rim": [False]}))


@pytest.fixture(scope="module")
def league():
    rng = np.random.default_rng(0)
    skill = {100 + i: rng.normal(0, 0.05, 2) for i in range(40)}
    seasons = [fake_season(rng, f"20{y}-{y + 1}", skill, widen=1.8) for y in (17, 18, 19)]
    bio = pd.DataFrame({"player_id": list(skill), "birth": 1990.0})
    return prepare(seasons, dict.fromkeys(skill, 2010), bio), skill


def test_design_and_prediction_agree(league):
    s = league[0].seasons[0]
    rng = np.random.default_rng(1)
    v = rng.standard_normal(2 * len(s.pids))
    rows = rng.choice(s.n, 500, replace=False)
    p = len(s.pids)
    np.testing.assert_allclose(s.X(rows) @ v, s.net(v[:p], v[p:], rows), atol=1e-12)
    assert (np.asarray(abs(s.X(rows)).sum(1)).ravel() == np.where(s.playoffs[rows], 20, 10)).all()


def test_plain_view_ignores_twins(league):
    s = league[0].seasons[0]
    m = plain(s, moments(s))
    n = s.n_real
    assert m.A.shape == (2 * n + len(FIXED),) * 2
    counts = np.bincount(s.off.ravel(), minlength=n)
    np.testing.assert_allclose(np.diag(m.A)[:n], counts)


def test_twins_have_no_box_score(league):
    pr = league[0]
    Z = pr.feature(0)
    n = pr.seasons[0].n_real
    assert (Z[n:] == 0).all() and np.abs(Z[:n]).sum() > 0


def test_a_playoff_riser_is_found(league):
    """One ordinary player is 12 points better in the playoffs, every year."""
    pr, skill = league
    from fablerapm.evaluate import with_response
    hero = 107
    ys = []
    for s in pr.seasons:
        j = int(np.flatnonzero(s.pids == hero)[0])
        ys.append(s.y + 0.12 * ((s.off == j).any(1) & s.playoffs))
    lifted = with_response(pr, ys)
    lifted.seasons = [type(s)(**{**s.__dict__, "y": y}) for s, y in zip(pr.seasons, ys)]
    h = Hyper(8, 8, 0, 0.9, 0.9)
    f = fit_model(lifted, h, overlap=0.0, luck=None)
    before = fit_model(pr, h, overlap=0.0, luck=None)
    s = pr.seasons[-1]
    n = s.n_real
    gain = lambda g: (playoff_ratings(lifted, g)[s.season][0] - g.off[s.season][:n])
    change = gain(f) - gain(before)
    # the raw result shows (nearly) the whole effect; the rating believes part
    result, se = playoff_results(lifted, f)[s.season]
    was, _ = playoff_results(pr, before)[s.season]
    j = int(np.flatnonzero(s.pids == hero)[0])
    assert 8 < (result - was)[j] < 16 and change[j] < (result - was)[j]
    assert 1 < se[j] < 8
    assert s.pids[change.argmax()] == hero and change.max() > 2
    rows = np.flatnonzero(s.playoffs)
    y = ys[-1][rows]
    full = predict(s, rows, f.off[s.season], f.deff[s.season], f.fixed[s.season])
    none = predict(s, rows, np.r_[f.off[s.season][:n], np.zeros(len(s.pids) - n)],
                   np.r_[f.deff[s.season][:n], np.zeros(len(s.pids) - n)], f.fixed[s.season])
    assert np.mean((y - full) ** 2) < np.mean((y - none) ** 2)


def test_playoff_lift_grows_with_the_rating():
    q = edge(np.array([-3.0, 0.0, 4.0, 8.0]), np.array([1.0, 1.0, 1.0, 1.0]))
    np.testing.assert_allclose(q, [0, 0, 1.75, 5.75])         # the average is 2.25
    # the average is over playing time, so a star who never plays moves nothing
    np.testing.assert_allclose(edge(np.array([1.0, 50.0]), np.array([1.0, 0.0])), [0, 49])


def test_playoff_rating_adds_the_lift(league):
    pr, _ = league
    f = fit_model(pr, Hyper(4, 4, 0, 0.9, 0.9), overlap=0.0, luck=None)
    s = pr.seasons[0]
    n = s.n_real
    o, d = playoff_ratings(pr, f)[s.season]
    q, k = f.edge[s.season], s.twin
    has = k >= 0
    # whoever played in the playoffs: exactly regular self plus twin
    np.testing.assert_allclose(o[has], (f.off[s.season][:n] + f.off[s.season][k])[has])
    np.testing.assert_allclose(d[has], (f.deff[s.season][:n] + f.deff[s.season][k])[has])
    assert q.max() > 0 and PLAYOFF_LIFT[0] > 0


def test_uncertainty_matches_brute_force(league):
    pr, _ = league
    f = fit_model(pr, Hyper(4, 4, 0.3, 0.9, 0.9), overlap=0.0, luck=None, want_cov=True)
    s = pr.seasons[1]
    n, P = s.n_real, len(s.pids)
    V = uncertainty(pr, f)[s.season]
    F = f.cov[s.season] * 1e4
    w_o = np.bincount(s.off.ravel(), minlength=n) / s.off.size
    w_d = np.bincount(s.deff.ravel(), minlength=n) / s.deff.size
    from fablerapm.evaluate import PLAYOFF_LIFT_SE
    for j in (0, 7, 23):
        assert s.twin[j] >= 0
        reg = np.zeros((2, 2 * P))                  # his centred offence and defence
        reg[0, j], reg[1, P + j] = 1, 1
        reg[0, :n] -= w_o
        reg[1, P:P + n] -= w_d
        two = np.zeros((2, 2 * P))
        two[0, s.twin[j]], two[1, P + s.twin[j]] = 1, 1
        q = f.edge[s.season][j] ** 2
        b = [PLAYOFF_LIFT_SE[0] ** 2 * q, PLAYOFF_LIFT_SE[1] ** 2 * q]
        for m, pick, extra in ((0, [1, 0], b[0]), (1, [0, 1], b[1]), (2, [1, 1], sum(b))):
            a, c = np.array(pick) @ reg, np.array(pick) @ two
            np.testing.assert_allclose(V[m, :, j], [a @ F @ a, a @ F @ c, c @ F @ c + extra],
                                       rtol=1e-8)


def test_mixing_regular_season_and_playoffs():
    from fablerapm.ratings import mixed
    r = pd.DataFrame({
        "orapm": [1.0], "drapm": [2.0], "rapm": [3.0],
        "playoff_orapm": [2.0], "playoff_drapm": [2.0], "playoff_rapm": [4.0],
        **{f"{m}_sd": [1.0] for m in ("orapm", "drapm", "rapm")},
        **{f"playoff_{m}_sd": [2.0] for m in ("orapm", "drapm", "rapm")},
        **{f"playoff_{m}_cov": [1.0] for m in ("orapm", "drapm", "rapm")}})
    m = mixed(r, 0.5, sure=0.9).iloc[0]
    assert m["rapm"] == 3.5
    assert m["rapm_sd"] == pytest.approx(np.sqrt(0.25 + 1.0 + 0.5))
    assert m["rapm_floor"] == pytest.approx(3.5 - 1.2816 * m["rapm_sd"], abs=1e-3)
    assert mixed(r, 0.0).iloc[0]["rapm_sd"] == 1.0
    assert mixed(r, 1.0).iloc[0]["rapm"] == 4.0


def test_tracking_stats_only_count_where_recorded():
    pids = np.array([1, 2, 3])
    box = pd.DataFrame({c: 100 for c in BOX}, index=range(3)).assign(player_id=pids, fold=0)
    t = pd.DataFrame({"player_id": pids, "min": 1000.0, "deflections": [300, 100, 100],
                      "charges_drawn": np.nan})
    h = build_history([box, box], [2016, 2017], 5, pd.DataFrame({"player_id": [], "birth": []}),
                      {1: 2010, 2: 2010, 3: 2010}, {"hustle": {2017: t}})
    j = [FEATURES.index(c) for c in TRACKED]
    Z = features(h, 1, list(range(5)), pids)
    d = FEATURES.index("deflections")
    assert Z[0, d] > 0.5 > 0 > Z[1, d]
    assert (Z[:, FEATURES.index("charges_drawn")] == 0).all()
    assert (features(h, 1, list(range(5)), pids, tracking=False)[:, j] == 0).all()
    assert (features(h, 0, list(range(5)), pids, usable=[0])[:, j] == 0).all()


def test_only_forecasts_use_a_shared_age_curve(league):
    from fablerapm.boxprior import AGE, FEATURES
    from fablerapm.evaluate import forecast
    pr, _ = league
    ix = [FEATURES.index(a) for a in AGE]
    assert not pr.aging and (pr.feature(1)[:, ix] == 0).all()
    f = fit_model(pr, Hyper(4, 4, 0, 0.9, 0.9), overlap=0.0, luck=None)
    k = len(FEATURES)
    np.testing.assert_allclose(f.beta[ix + [k + i for i in ix]], 0, atol=1e-12)
    from dataclasses import replace
    old = replace(pr, aging=True)
    assert (old.feature(1)[:, ix[0]] != 0).any()
    from fablerapm.evaluate import with_response
    kept = with_response(old, [s.y for s in old.seasons])       # every fit goes through this
    assert kept.aging and kept.tracking == old.tracking
    gains, detail = forecast(pr, Hyper(4, 4, 0, 0.9, 0.9), Hyper(4, 4, 0, 0.9, 0.9), min_history=2)
    assert np.isfinite(detail["nats"]).all() and "new model" in gains
