"""The solver against brute force, and recovery of known truths."""

import numpy as np
import pytest

from fablerapm.dataset import FIXED, Moments
from fablerapm.evaluate import cv_lambda, ridge
from fablerapm.model import Hyper, combine, fit, make_block, optimise, star_scales

F = len(FIXED)


def world(rng, n_seasons=4, n_players=24, n=4000, hyper=Hyper(4, 3, 0.2, 0.8, 0.7), beta=None,
          noise=1.1, folds=3):
    """Simulated league with career gaps, optional box features, known truth."""
    S, T, Q = hyper.transition()
    L, LQ = np.linalg.cholesky(S), np.linalg.cholesky(Q)
    u = {}
    blocks, truth, rows = [], [], []
    for t in range(n_seasons):
        pids = np.sort(rng.choice(np.arange(100, 100 + n_players), n_players - 4, replace=False))
        for p in range(100, 100 + n_players):
            u[p] = L @ rng.standard_normal(2) if t == 0 else T @ u[p] + LQ @ rng.standard_normal(2)
        P = len(pids)
        Z = rng.standard_normal((P, 2)) if beta is not None else None
        o = np.array([u[p][0] for p in pids])
        d = np.array([u[p][1] for p in pids])
        if beta is not None:
            o, d = o + Z @ beta[:2], d + Z @ beta[2:]
        W = np.zeros((n, 2 * P + F))
        for i in range(n):
            ten = rng.choice(P, 10, replace=False)
            W[i, ten[:5]] = 1
            W[i, P + ten[5:]] = -1
        W[:, 2 * P] = 1
        W[:, 2 * P + 1] = rng.choice([-0.5, 0.5], n)
        W[:, 2 * P + 2:] = rng.standard_normal((n, F - 2))
        y = W[:, :2 * P] @ np.r_[o, d] + 1.1 + 0.03 * W[:, 2 * P + 1] + noise * rng.standard_normal(n)
        lab = np.arange(n) % folds
        ms = [Moments(W[lab == k].T @ W[lab == k], W[lab == k].T @ y[lab == k],
                      float(y[lab == k] @ y[lab == k]), int((lab == k).sum())) for k in range(folds)]
        m = ms[0]
        for x in ms[1:]:
            m = m + x
        age = 20.0 + (pids - 100) * 0.7 + t
        blocks.append(make_block(f"s{t}", pids, m, Z, ms if beta is not None else None,
                                 [Z] * folds if beta is not None else None, age))
        truth.append((o, d))
        rows.append((W, y))
    return blocks, truth, rows


def dense(blocks, rows, hyper, loosen=None):
    """The same posterior written out as one big textbook Gaussian."""
    S, T, Q = hyper.transition()
    q = len(S)
    states = [(t, int(p)) for t, b in enumerate(blocks) for p in b.pids]
    players = sorted({p for _, p in states})
    n_t = len(blocks)
    ages = {}
    for t, b in enumerate(blocks):
        for p, a in zip(b.pids, b.age):
            ages[int(p)] = a - t
    # prior covariance of each player's full path, from his first season on
    cov = {}
    for p in players:
        t0 = min(t for t, r in states if r == p)
        lo = (loosen or {}).get(p, 1.0)
        V = {(t0, t0): S * lo}
        for t in range(t0 + 1, n_t):
            for s in range(t0, t):
                V[s, t] = V[s, t - 1] @ T.T
                V[t, s] = V[s, t].T
            g = hyper.drift_scale(np.array([ages[p] + t - 1]))[0]
            V[t, t] = T @ V[t - 1, t - 1] @ T.T + Q * g * lo
        cov[p] = V
    N = 2 * len(states)
    K = np.zeros((N, N))
    for i, (t, p) in enumerate(states):
        for j, (s, r) in enumerate(states):
            if p == r:
                K[np.ix_([2 * i, 2 * i + 1], [2 * j, 2 * j + 1])] = cov[p][t, s][:2, :2]
    X, y, s2, row = [], [], [], 0
    total = sum(len(r[1]) for r in rows)
    D = np.zeros((total, N))
    G = np.zeros((total, F * n_t))
    pos = 0
    for t, (b, (W, yy)) in enumerate(zip(blocks, rows)):
        P = len(b.pids)
        n = len(yy)
        for j in range(P):
            D[row:row + n, 2 * (pos + j)] = W[:, j]
            D[row:row + n, 2 * (pos + j) + 1] = W[:, P + j]
        G[row:row + n, F * t:F * (t + 1)] = W[:, 2 * P:]
        y.append(yy)
        s2.append(np.full(n, b.sigma2))
        pos += P
        row += n
    y, s2 = np.concatenate(y), np.concatenate(s2)
    H = np.zeros((N + F * n_t,) * 2)
    H[:N, :N] = np.linalg.inv(K)
    M = np.hstack([D, G])
    H += M.T @ (M / s2[:, None])
    H[N:, N:] += 1e-8 * np.eye(F * n_t)
    C = np.linalg.inv(H)
    x = C @ (M.T @ (y / s2))
    return x[:N].reshape(-1, 2), C[:N, :N], states


@pytest.mark.parametrize("hyper", [
    Hyper(4, 3, 0.3, 0.8, 0.6),
    Hyper(4, 3, 0.3, 0.8, 0.6, young=0.5, old=0.7),
    Hyper(4, 3, 0.3, 0.8, 0.6, trend_o=0.8, trend_d=0.5, phi=0.7),
])
@pytest.mark.parametrize("stars", [None, {101: 3.0, 107: 0.5}])
def test_block_solver_equals_dense_algebra(hyper, stars):
    rng = np.random.default_rng(1)
    blocks, _, rows = world(rng, n_seasons=4, n_players=16, n=300)
    f = fit(blocks, hyper, want_cov=True, loosen=stars)
    x, C, states = dense(blocks, rows, hyper, stars)
    got = np.concatenate([np.column_stack([f.off[b.season], f.deff[b.season]]) for b in blocks])
    np.testing.assert_allclose(got, 100 * x, atol=1e-6)
    var = np.concatenate([np.diag(f.cov[b.season]).reshape(2, -1).T.ravel() for b in blocks])
    np.testing.assert_allclose(var, np.diag(C), rtol=1e-6)


def test_likelihood_equals_dense_gaussian_up_to_a_constant():
    """Differences in log-likelihood between hyperparameters must be exact."""
    rng = np.random.default_rng(2)
    blocks, _, rows = world(rng, n_seasons=3, n_players=14, n=120)
    h1, h2 = Hyper(4, 3, 0.3, 0.8, 0.6), Hyper(2, 5, -0.2, 0.3, 0.9)

    def ll(h):
        S, T, Q = h.transition()
        n = sum(len(r[1]) for r in rows)
        V = np.zeros((n, n))
        off = np.r_[0, np.cumsum([len(r[1]) for r in rows])]
        for a in range(3):
            for b in range(3):
                Ra, Rb = rows[a][0], rows[b][0]
                Pa, Pb = blocks[a].pids, blocks[b].pids
                lag = np.linalg.matrix_power(T, abs(a - b))
                C = S @ lag.T if b > a else lag @ S
                same = (Pa[:, None] == Pb[None]).astype(float)
                big = np.kron(C, same)
                V[off[a]:off[a + 1], off[b]:off[b + 1]] = (
                    Ra[:, :2 * len(Pa)] @ big @ Rb[:, :2 * len(Pb)].T)
        for a in range(3):
            i = slice(off[a], off[a + 1])
            G = rows[a][0][:, 2 * len(blocks[a].pids):]
            V[i, i] += blocks[a].sigma2 * np.eye(off[a + 1] - off[a]) + 1e8 * G @ G.T
        y = np.concatenate([r[1] for r in rows])
        return -0.5 * (y @ np.linalg.solve(V, y) + np.linalg.slogdet(V)[1])

    want = ll(h1) - ll(h2)
    got = fit(blocks, h1).loglik - fit(blocks, h2).loglik
    assert got == pytest.approx(want, abs=1e-3)


def test_recovers_players_and_box_weights():
    rng = np.random.default_rng(3)
    beta = np.array([0.03, -0.02, 0.0, 0.04])
    blocks, truth, _ = world(rng, n=20000, beta=beta, hyper=Hyper(3, 3, 0, 0.8, 0.8))
    f = fit(blocks, Hyper(3, 3, 0, 0.8, 0.8))
    np.testing.assert_allclose(f.beta, beta, atol=0.012)
    t = np.concatenate([o - o.mean() for o, _ in truth])
    e = np.concatenate([f.off[b.season] - f.off[b.season].mean() for b in blocks])
    assert np.corrcoef(t, e)[0, 1] > 0.9


def test_uncertainty_is_calibrated():
    z = []
    h = Hyper(4, 4, 0, 0.7, 0.7)
    for seed in range(12):
        blocks, truth, _ = world(np.random.default_rng(seed), n=1500, hyper=h)
        f = fit(blocks, h, want_cov=True)
        for b, (o, d) in zip(blocks, truth):
            C = f.cov[b.season] * 1e4
            P = len(o)
            z.append((f.off[b.season][0] - f.off[b.season][1] - 100 * (o[0] - o[1]))
                     / np.sqrt(C[0, 0] + C[1, 1] - 2 * C[0, 1]))
            z.append((f.deff[b.season][2] - 100 * d[2]) / np.sqrt(C[P + 2, P + 2]))
    assert 0.8 < np.std(z) < 1.2


def test_uncertainty_includes_the_box_weights():
    """Short fits learn box weights poorly; the +/- has to admit it."""
    z = []
    h = Hyper(2, 2, 0, 0.5, 0.5)
    for seed in range(60):
        rng = np.random.default_rng(seed)
        beta = rng.normal(0, 0.03, 4)          # the prior the model assumes
        blocks, truth, _ = world(rng, n_seasons=1, n=600, hyper=h, beta=beta)
        f = fit(blocks, h, want_cov=True)
        s = blocks[0].season
        C, P = f.cov[s] * 1e4, len(truth[0][0])
        i, j = np.argmax(f.off[s]), np.argmin(f.off[s])
        z.append((f.off[s][i] - f.off[s][j] - 100 * (truth[0][0][i] - truth[0][0][j]))
                 / np.sqrt(C[i, i] + C[j, j] - 2 * C[i, j]))
    assert 0.8 < np.sqrt(np.mean(np.square(z))) < 1.25


def test_combined_fit_keeps_each_sides_uncertainty():
    rng = np.random.default_rng(8)
    blocks, _, _ = world(rng, n_seasons=2, n=800)
    a = fit(blocks, Hyper(4, 3, 0.3, 0.8, 0.7), want_cov=True)
    b = fit(blocks, Hyper(4, 1, 0.3, 0.8, 0.7), want_cov=True)
    c = combine(a, b)
    s = blocks[0].season
    p = len(a.off[s])
    np.testing.assert_allclose(np.diag(c.cov[s])[:p], np.diag(a.cov[s])[:p])
    np.testing.assert_allclose(np.diag(c.cov[s])[p:], np.diag(b.cov[s])[p:])
    assert np.linalg.eigvalsh(c.cov[s]).min() > 0


def test_optimiser_finds_the_right_scale():
    rng = np.random.default_rng(5)
    blocks, _, _ = world(rng, n_seasons=6, n_players=40, n=8000, hyper=Hyper(5, 2, 0, 0.8, 0.8))
    h, _ = optimise(blocks, Hyper(3, 3, 0, 0.8, 0.8), free=("sd_o", "sd_d"), max_evals=40)
    assert 3.8 < h.sd_o < 6.5 and 1.2 < h.sd_d < 3.0


def test_star_scales_single_out_the_outlier():
    rng = np.random.default_rng(6)
    h = Hyper(2, 2, 0, 0.9, 0.9)
    blocks, _, rows = world(rng, n_seasons=4, n_players=30, n=12000, hyper=h)
    # give one player a skill level the prior thinks nearly impossible
    out = []
    for b, (W, y) in zip(blocks, rows):
        j = np.flatnonzero(b.pids == 110)
        y = y + (0.12 * W[:, j[0]] if len(j) else 0)
        m = Moments(W.T @ W, W.T @ y, float(y @ y), len(y))
        out.append(make_block(b.season, b.pids, m, age=b.age))
    scale = star_scales(out, h, nu=4)
    assert max(scale, key=scale.get) == 110 and scale[110] > 2


def test_plain_ridge_matches_normal_equations_and_cv_is_sane():
    rng = np.random.default_rng(7)
    _, _, rows = world(rng, n_seasons=1, n=6000)
    W, y = rows[0]
    folds = [np.arange(len(y)) % 5 == k for k in range(5)]
    ms = [Moments(W[i].T @ W[i], W[i].T @ y[i], float(y[i] @ y[i]), int(i.sum())) for i in folds]
    lam = cv_lambda(ms)
    w = ridge(W.T @ W, W.T @ y, lam)
    grad = W.T @ (W @ w - y)
    p2 = W.shape[1] - F
    np.testing.assert_allclose(grad[:p2] + lam * w[:p2], 0, atol=1e-6)
    np.testing.assert_allclose(grad[p2:], 0, atol=1e-2)
    assert 250 <= lam <= 40000
