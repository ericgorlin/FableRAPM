"""Dynamic Bayesian RAPM.

Observation, for possession i of season s:

    points_i = mu_s + (home, playoffs, margin effects)_s
               + sum(offence of the 5 attackers) - sum(defence of the 5 defenders)
               + noise,                       noise ~ N(0, sigma_s^2)

Prior, for player p:

    skill_{p,s} = box_{p,s} . beta + u_{p,s}
    u_{p,s+1}   = rho * u_{p,s} + innovation        (offence and defence, 2-vector)

``u`` is what lineups reveal beyond the box score. It is stationary with
covariance S (offence sd, defence sd, their correlation) and persists from
season to season with rho. Classic single-season RAPM is the special case
beta = 0, rho = 0: ridge regression with lambda = sigma^2 / tau^2. Here the
ridge penalty, the pull towards last season (and *next* season), and the box
prior are all consequences of one likelihood, and all of their strengths are
learned by maximising it.

The posterior is Gaussian and exact. Players only meet inside a season and
seasons only touch through the same player, so the precision matrix is block
tridiagonal with ~1,000-wide blocks: thirty seasons solve in seconds.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .dataset import FIXED, Moments

_LOOSE = 1e-8  # precision of the flat prior on nuisance effects


@dataclass
class Hyper:
    """Learned prior parameters. Standard deviations are points per 100."""

    sd_o: float = 1.8
    sd_d: float = 1.6
    corr: float = 0.0
    rho_o: float = 0.85
    rho_d: float = 0.85

    def cov(self) -> np.ndarray:
        o, d = self.sd_o / 100, self.sd_d / 100
        return np.array([[o * o, self.corr * o * d], [self.corr * o * d, d * d]])

    def to_vec(self) -> np.ndarray:
        return np.array([np.log(self.sd_o), np.log(self.sd_d), np.arctanh(self.corr),
                         np.arctanh(self.rho_o), np.arctanh(self.rho_d)])

    @classmethod
    def from_vec(cls, v) -> "Hyper":
        return cls(float(np.exp(v[0])), float(np.exp(v[1])), float(np.tanh(v[2])),
                   float(np.tanh(v[3])), float(np.tanh(v[4])))


@dataclass
class Block:
    """Everything the solver needs about one season."""

    season: str
    pids: np.ndarray
    m: Moments
    sigma2: float
    Z: np.ndarray | None = None      # (p, k) features used for the point estimate
    # cross-fitted products: each fold's possessions see features computed
    # from the OTHER folds, so a hot shooting night cannot both raise a
    # player's box score and be "explained" by it
    WZ: np.ndarray | None = None     # W' W Zfull, (2p+f, 2k)
    ZZ: np.ndarray | None = None     # (2k, 2k)
    Zb: np.ndarray | None = None     # (2k,)


def make_block(season, pids, m: Moments, Z=None, fold_moments=None, fold_Z=None) -> Block:
    yhat = np.linalg.solve(m.A[-len(FIXED):, -len(FIXED):] + _LOOSE * np.eye(len(FIXED)),
                           m.b[-len(FIXED):])
    sigma2 = (m.yy - yhat @ m.b[-len(FIXED):]) / m.n
    blk = Block(season, np.asarray(pids), m, sigma2, Z)
    if Z is not None:
        p, k = Z.shape
        blk.WZ = np.zeros((len(m.b), 2 * k))
        blk.ZZ = np.zeros((2 * k, 2 * k))
        blk.Zb = np.zeros(2 * k)
        for mf, zf in zip(fold_moments, fold_Z):
            AZ = np.hstack([mf.A[:, :p] @ zf, mf.A[:, p:2 * p] @ zf])
            blk.WZ += AZ
            blk.ZZ += np.vstack([zf.T @ AZ[:p], zf.T @ AZ[p:2 * p]])
            blk.Zb += np.r_[zf.T @ mf.b[:p], zf.T @ mf.b[p:2 * p]]
    return blk


@dataclass
class Fit:
    hyper: Hyper
    seasons: list[str]
    pids: dict[str, np.ndarray]
    off: dict[str, np.ndarray]           # points per 100, higher is better
    deff: dict[str, np.ndarray]
    fixed: dict[str, np.ndarray]         # points per possession
    beta: np.ndarray | None = None       # (2k,) per possession
    box_off: dict[str, np.ndarray] = field(default_factory=dict)
    box_def: dict[str, np.ndarray] = field(default_factory=dict)
    cov: dict[str, np.ndarray] = field(default_factory=dict)  # (2p, 2p) per-possession units
    loglik: float = np.nan


class _Chain:
    """Links between consecutive seasons, with filler states for gap years."""

    def __init__(self, blocks: list[Block]):
        seen: dict[int, list[int]] = {}
        for t, b in enumerate(blocks):
            for p in b.pids:
                seen.setdefault(int(p), []).append(t)
        extra: list[list[int]] = [[] for _ in blocks]
        for p, ts in seen.items():
            for a, c in zip(ts, ts[1:]):
                for t in range(a + 1, c):
                    extra[t].append(p)
        self.ids = [np.r_[b.pids, np.array(e, dtype=b.pids.dtype)] for b, e in zip(blocks, extra)]
        self.links = []       # (rows in t, rows in t+1) of the same player
        where = [{int(p): i for i, p in enumerate(ids)} for ids in self.ids]
        for t in range(len(blocks) - 1):
            both = [(i, where[t + 1][p]) for p, i in where[t].items() if p in where[t + 1]]
            a = np.array(both, dtype=np.int64).reshape(-1, 2)
            self.links.append((a[:, 0], a[:, 1]))


def _prior_blocks(chain: _Chain, h: Hyper, f: int):
    """Prior precision: diagonal blocks, off-diagonal pieces, log-determinant."""
    S = h.cov()
    F = np.diag([h.rho_o, h.rho_d])
    Q = S - F @ S @ F.T
    Si, Qi = np.linalg.inv(S), np.linalg.inv(Q)
    fwd = F.T @ Qi @ F
    off = -F.T @ Qi            # coupling (t, t+1)
    ldS, ldQ = np.linalg.slogdet(Si)[1], np.linalg.slogdet(Qi)[1]
    diags, logdet = [], 0.0
    T = len(chain.ids)
    for t in range(T):
        n = len(chain.ids[t])
        has_prev = np.zeros(n, bool)
        has_next = np.zeros(n, bool)
        if t > 0:
            has_prev[chain.links[t - 1][1]] = True
        if t < T - 1:
            has_next[chain.links[t][0]] = True
        logdet += has_prev.sum() * ldQ + (~has_prev).sum() * ldS
        diags.append([[np.where(has_prev, Qi[i, j], Si[i, j]) + has_next * fwd[i, j]
                       for j in range(2)] for i in range(2)])
    return diags, off, logdet


class Solver:
    """Block-Cholesky of the posterior precision for one set of hyperparameters."""

    def __init__(self, blocks: list[Block], hyper: Hyper):
        self.blocks, self.h = blocks, hyper
        self.chain = _Chain(blocks)
        f = self.f = len(FIXED)
        diags, off, self.prior_logdet = _prior_blocks(self.chain, hyper, f)
        self.off = off
        self.maps = []
        self.chol = []
        self.logdet = 0.0
        prev_G = None
        for t, b in enumerate(blocks):
            p, n = len(b.pids), len(self.chain.ids[t])
            dim = 2 * n + f
            # layout: [offence n | defence n | fixed f]
            where = np.r_[np.arange(p), n + np.arange(p), 2 * n + np.arange(f)]
            self.maps.append(where)
            K = np.zeros((dim, dim))
            K[np.ix_(where, where)] = b.m.A / b.sigma2
            d = diags[t]
            i = np.arange(n)
            for a in range(2):
                for c in range(2):
                    K[a * n + i, c * n + i] += d[a][c]
            K[2 * n + np.arange(f), 2 * n + np.arange(f)] += _LOOSE
            if prev_G is not None:
                K -= prev_G
            cf = cho_factor(K, lower=True, check_finite=False)
            self.chol.append(cf)
            self.logdet += 2 * np.log(np.diag(cf[0])).sum()
            prev_G = None
            if t < len(blocks) - 1:
                C = self._coupling(t)
                V = cho_solve(cf, C, check_finite=False)
                self._store(t, V)
                prev_G = C.T @ V
        # flat-prior normalisation of the nuisance effects is constant: skip

    def _store(self, t, V):
        if not hasattr(self, "V"):
            self.V = {}
        self.V[t] = V          # inv(K_t) C_t

    def _coupling(self, t) -> np.ndarray:
        n, m = len(self.chain.ids[t]), len(self.chain.ids[t + 1])
        C = np.zeros((2 * n + self.f, 2 * m + self.f))
        a, c = self.chain.links[t]
        for i in range(2):
            for j in range(2):
                C[i * n + a, j * m + c] = self.off[i, j]
        return C

    def expand(self, t, v):
        """Data-space vector/matrix (2p+f, ...) -> solver layout."""
        dim = 2 * len(self.chain.ids[t]) + self.f
        out = np.zeros((dim,) + v.shape[1:])
        out[self.maps[t]] = v
        return out

    def solve(self, rhs: list[np.ndarray]) -> list[np.ndarray]:
        T = len(rhs)
        r = [rhs[0]]
        for t in range(1, T):
            r.append(rhs[t] - self.V[t - 1].T @ r[t - 1])
        x = [None] * T
        x[-1] = cho_solve(self.chol[-1], r[-1], check_finite=False)
        for t in range(T - 2, -1, -1):
            x[t] = cho_solve(self.chol[t], r[t], check_finite=False) - self.V[t] @ x[t + 1]
        return x

    def marginal_cov(self) -> list[np.ndarray]:
        """Posterior covariance of each season's block (diagonal of the inverse)."""
        T = len(self.chol)
        out = [None] * T
        dim = self.chol[-1][0].shape[0]
        out[-1] = cho_solve(self.chol[-1], np.eye(dim), check_finite=False)
        for t in range(T - 2, -1, -1):
            dim = self.chol[t][0].shape[0]
            out[t] = (cho_solve(self.chol[t], np.eye(dim), check_finite=False)
                      + self.V[t] @ out[t + 1] @ self.V[t].T)
        return out


BETA_SD = 0.03  # weak prior on box coefficients: 3 pts/100 per 1 sd of a stat


def fit(blocks: list[Block], hyper: Hyper, want_cov: bool = False,
        beta: np.ndarray | None = None) -> Fit:
    """Posterior means (and optionally covariances) given hyperparameters.

    ``beta`` fixes the box weights instead of estimating them -- used when
    forecasting, where weights must come from earlier seasons only.
    """
    sv = Solver(blocks, hyper)
    use_box = blocks[0].Z is not None
    rhs = [sv.expand(t, b.m.b / b.sigma2) for t, b in enumerate(blocks)]
    quad = sum(b.m.yy / b.sigma2 for b in blocks)
    ll = -0.5 * (sum(b.m.n * np.log(b.sigma2) for b in blocks) + sv.logdet - sv.prior_logdet)

    if use_box:
        k2 = blocks[0].ZZ.shape[0]
        R = [sv.expand(t, b.WZ / b.sigma2) for t, b in enumerate(blocks)]
        sol = sv.solve([np.column_stack([r, M]) for r, M in zip(rhs, R)])
        x0 = [s[:, 0] for s in sol]
        if beta is None:
            H = sum(b.ZZ / b.sigma2 for b in blocks) + np.eye(k2) / BETA_SD ** 2
            g = sum(b.Zb / b.sigma2 for b in blocks)
            for M, s in zip(R, sol):
                H -= M.T @ s[:, 1:]
                g -= M.T @ s[:, 0]
            H = (H + H.T) / 2
            beta = np.linalg.solve(H, g)
            ll += 0.5 * g @ beta - 0.5 * np.linalg.slogdet(H * BETA_SD ** 2)[1]
        ll += 0.5 * (sum(r @ x for r, x in zip(rhs, x0)) - quad)
        # Point estimate: beta was learned cross-fitted, but is applied to
        # features from all the games at hand.
        k = k2 // 2
        rhs2 = []
        for t, b in enumerate(blocks):
            p = len(b.pids)
            prior = np.r_[b.Z @ beta[:k], b.Z @ beta[k:]]
            rhs2.append(sv.expand(t, (b.m.b - b.m.A[:, :2 * p] @ prior) / b.sigma2))
        x = sv.solve(rhs2)
    else:
        x = sv.solve(rhs)
        ll += 0.5 * (sum(r @ v for r, v in zip(rhs, x)) - quad)

    out = Fit(hyper, [b.season for b in blocks], {}, {}, {}, {}, beta, loglik=float(ll))
    covs = sv.marginal_cov() if want_cov else None
    for t, b in enumerate(blocks):
        p, n = len(b.pids), len(sv.chain.ids[t])
        o, d = x[t][:p].copy(), x[t][n:n + p].copy()
        if use_box:
            k = len(beta) // 2
            bo, bd = b.Z @ beta[:k], b.Z @ beta[k:]
            out.box_off[b.season], out.box_def[b.season] = 100 * bo, 100 * bd
            o += bo
            d += bd
        out.pids[b.season] = b.pids
        out.off[b.season], out.deff[b.season] = 100 * o, 100 * d
        out.fixed[b.season] = x[t][2 * n:]
        if want_cov:
            i = np.r_[np.arange(p), n + np.arange(p)]
            out.cov[b.season] = covs[t][np.ix_(i, i)]
    return out


def optimise(blocks: list[Block], start: Hyper | None = None, tie_seasons: bool = True,
             max_evals: int = 120, log=None) -> tuple[Hyper, float]:
    """Maximise the marginal likelihood over the prior parameters.

    ``tie_seasons=False`` pins rho at 0: independent seasons, i.e. plain RAPM
    with an optimally chosen ridge penalty.
    """
    from scipy.optimize import minimize

    start = start or Hyper()
    v0 = start.to_vec()
    free = np.arange(5) if tie_seasons else np.arange(3)
    if not tie_seasons:
        v0[3:] = 0.0
    evals = 0

    def nll(z):
        nonlocal evals
        evals += 1
        v = v0.copy()
        v[free] = z
        if np.any(np.abs(v[2:]) > 4):
            return 1e12
        h = Hyper.from_vec(v)
        try:
            val = -fit(blocks, h).loglik
        except np.linalg.LinAlgError:
            return 1e12
        if log:
            log(f"{evals:3d} {-val:.2f} {h}")
        return val

    simplex = np.vstack([v0[free]] + [v0[free] + 0.25 * e for e in np.eye(len(free))])
    res = minimize(nll, v0[free], method="Nelder-Mead",
                   options=dict(initial_simplex=simplex, maxfev=max_evals, xatol=0.01, fatol=0.1))
    v = v0.copy()
    v[free] = res.x
    return Hyper.from_vec(v), -float(res.fun)
