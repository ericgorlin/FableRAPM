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
from scipy import sparse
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
    # how much faster (log variance) skill moves for the young and the old,
    # per 5 years before age 25 / after age 31
    young: float = 0.0
    old: float = 0.0
    # personal trends: each career gets its own slope, wandering with
    # persistence phi. Zero switches them off.
    trend_o: float = 0.0
    trend_d: float = 0.0
    phi: float = 0.8

    @property
    def has_trend(self) -> bool:
        return self.trend_o > 0 or self.trend_d > 0

    def transition(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(initial covariance, transition matrix, innovation covariance).

        State is (offence, defence) or, with trends, (offence, defence,
        offence slope, defence slope).
        """
        S, F = self.cov(), np.diag([self.rho_o, self.rho_d])
        Q = S - F @ S @ F.T
        if not self.has_trend:
            return S, F, Q
        V = np.diag([max(self.trend_o, 1e-3), max(self.trend_d, 1e-3)]) ** 2 / 1e4
        Z = np.zeros((2, 2))
        return (np.block([[S, Z], [Z, V]]),
                np.block([[F, np.eye(2)], [Z, self.phi * np.eye(2)]]),
                np.block([[Q, Z], [Z, V * (1 - self.phi ** 2)]]))

    def drift_scale(self, age: np.ndarray) -> np.ndarray:
        """Innovation variance multiplier for a move made at a given age."""
        return np.exp(self.young * np.maximum(25 - age, 0) / 5
                      + self.old * np.maximum(age - 31, 0) / 5)

    def cov(self) -> np.ndarray:
        o, d = self.sd_o / 100, self.sd_d / 100
        return np.array([[o * o, self.corr * o * d], [self.corr * o * d, d * d]])

    def to_vec(self) -> np.ndarray:
        return np.array([np.log(self.sd_o), np.log(self.sd_d), np.arctanh(self.corr),
                         np.arctanh(self.rho_o), np.arctanh(self.rho_d), self.young, self.old,
                         np.log(max(self.trend_o, 1e-3)), np.log(max(self.trend_d, 1e-3)),
                         np.arctanh(self.phi)])

    @classmethod
    def from_vec(cls, v) -> "Hyper":
        small = lambda x: 0.0 if x < np.log(2e-3) else float(np.exp(x))
        return cls(float(np.exp(v[0])), float(np.exp(v[1])), float(np.tanh(v[2])),
                   float(np.tanh(v[3])), float(np.tanh(v[4])), float(v[5]), float(v[6]),
                   small(v[7]), small(v[8]), float(np.tanh(v[9])))


@dataclass
class Block:
    """Everything the solver needs about one season."""

    season: str
    pids: np.ndarray
    m: Moments
    sigma2: float
    Z: np.ndarray | None = None      # (p, k) features used for the point estimate
    age: np.ndarray | None = None    # (p,) used by age-dependent drift
    # cross-fitted products: each fold's possessions see features computed
    # from the OTHER folds, so a hot shooting night cannot both raise a
    # player's box score and be "explained" by it
    WZ: np.ndarray | None = None     # W' W Zfull, (2p+f, 2k)
    ZZ: np.ndarray | None = None     # (2k, 2k)
    Zb: np.ndarray | None = None     # (2k,)
    beta_sd: np.ndarray | None = None  # (2k,) prior sd of each box weight
    scale: np.ndarray | None = None  # (p,) multiplier on each player's prior variance


def make_block(season, pids, m: Moments, Z=None, fold_moments=None, fold_Z=None,
               age=None, scale=None, beta_sd=None) -> Block:
    yhat = np.linalg.solve(m.A[-len(FIXED):, -len(FIXED):] + _LOOSE * np.eye(len(FIXED)),
                           m.b[-len(FIXED):])
    sigma2 = (m.yy - yhat @ m.b[-len(FIXED):]) / m.n
    blk = Block(season, np.asarray(pids), m, sigma2, Z, age, beta_sd=beta_sd, scale=scale)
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
    beta_def: np.ndarray | None = None   # weights behind the defensive ratings
    def_shift: dict[str, float] = field(default_factory=dict)  # see evaluate.fit_model
    # points per possession already explained by lineup overlap, one per row
    overlap: dict[str, np.ndarray] = field(default_factory=dict)
    # points above average per real player: what his playoff lift is based on
    edge: dict[str, np.ndarray] = field(default_factory=dict)
    links: "Links | None" = None         # covariances between seasons, on request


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
        self.ages = []
        known: dict[int, float] = {}
        for t, (b, ids) in enumerate(zip(blocks, self.ids)):
            if b.age is not None:
                known.update({int(p): a - t for p, a in zip(b.pids, b.age)})
            self.ages.append(np.array([known.get(int(p), 27.0 - t) + t for p in ids]))
        self.links = []       # (rows in t, rows in t+1) of the same player
        where = [{int(p): i for i, p in enumerate(ids)} for ids in self.ids]
        for t in range(len(blocks) - 1):
            both = [(i, where[t + 1][p]) for p, i in where[t].items() if p in where[t + 1]]
            a = np.array(both, dtype=np.int64).reshape(-1, 2)
            self.links.append((a[:, 0], a[:, 1]))


def _prior_blocks(chain: _Chain, h: Hyper, loosen: dict[int, float] | None):
    """Prior precision: diagonal blocks, couplings, and log-determinant.

    ``loosen`` multiplies one player's whole prior variance (see
    ``star_scales``).
    """
    S, F, Q = h.transition()
    q = len(S)
    Si, Qi = np.linalg.inv(S), np.linalg.inv(Q)
    fwd, off = F.T @ Qi @ F, -F.T @ Qi
    ldS, ldQ = np.linalg.slogdet(Si)[1], np.linalg.slogdet(Qi)[1]
    diags, couplings, logdet = [], [], 0.0
    T = len(chain.ids)
    # precision multiplier of the state arriving at t (start or innovation)
    arrive, start = [], []
    for t in range(T):
        lo = np.array([(loosen or {}).get(int(p), 1.0) for p in chain.ids[t]])
        a = 1 / lo
        is_start = np.ones(len(lo), bool)
        if t > 0:
            i, j = chain.links[t - 1]
            is_start[j] = False
            a[j] = a[j] / h.drift_scale(chain.ages[t - 1][i])
        arrive.append(a)
        start.append(is_start)
    for t in range(T):
        n, a, st = len(chain.ids[t]), arrive[t], start[t]
        leave = np.zeros(n)
        if t < T - 1:
            i, j = chain.links[t]
            leave[i] = arrive[t + 1][j]
            couplings.append([[off[r, c] * arrive[t + 1][j] for c in range(q)] for r in range(q)])
        logdet += np.where(st, ldS, ldQ).sum() + q * np.log(a).sum()
        diags.append([[np.where(st, Si[r, c], Qi[r, c]) * a + leave * fwd[r, c]
                       for c in range(q)] for r in range(q)])
    return diags, couplings, logdet, q


class Solver:
    """Block-Cholesky of the posterior precision for one set of hyperparameters."""

    def __init__(self, blocks: list[Block], hyper: Hyper,
                 loosen: dict[int, float] | None = None):
        self.blocks, self.h = blocks, hyper
        scales = {int(p): float(v) for b in blocks if b.scale is not None
                  for p, v in zip(b.pids, b.scale) if v != 1.0}
        for p, v in (loosen or {}).items():
            scales[p] = scales.get(p, 1.0) * v
        self.chain = _Chain(blocks)
        f = self.f = len(FIXED)
        diags, self.off, self.prior_logdet, q = _prior_blocks(self.chain, hyper, scales)
        self.q = q
        self.maps = []
        self.chol = []
        self.logdet = 0.0
        prev_G = None
        for t, b in enumerate(blocks):
            p, n = len(b.pids), len(self.chain.ids[t])
            dim = q * n + f
            # layout: [offence n | defence n | (slopes 2n) | fixed f]
            where = np.r_[np.arange(p), n + np.arange(p), q * n + np.arange(f)]
            self.maps.append(where)
            K = np.zeros((dim, dim))
            K[np.ix_(where, where)] = b.m.A / b.sigma2
            d = diags[t]
            i = np.arange(n)
            for a in range(q):
                for c in range(q):
                    K[a * n + i, c * n + i] += d[a][c]
            K[q * n + np.arange(f), q * n + np.arange(f)] += _LOOSE
            if prev_G is not None:
                K -= prev_G
            cf = cho_factor(K, lower=True, check_finite=False)
            self.chol.append(cf)
            self.logdet += 2 * np.log(np.diag(cf[0])).sum()
            prev_G = None
            if t < len(blocks) - 1:
                C = self._coupling(t)
                V = cho_solve(cf, C.toarray(), check_finite=False)
                self._store(t, V)
                prev_G = np.asarray(C.T @ V)
        # flat-prior normalisation of the nuisance effects is constant: skip

    def _store(self, t, V):
        if not hasattr(self, "V"):
            self.V = {}
        self.V[t] = V          # inv(K_t) C_t

    def _coupling(self, t) -> sparse.csc_matrix:
        n, m, q = len(self.chain.ids[t]), len(self.chain.ids[t + 1]), self.q
        a, c = self.chain.links[t]
        ij = [(i, j) for i in range(q) for j in range(q)]
        return sparse.csc_matrix(
            (np.concatenate([self.off[t][i][j] for i, j in ij]),
             (np.concatenate([i * n + a for i, _ in ij]), np.concatenate([j * m + c for _, j in ij]))),
            shape=(q * n + self.f, q * m + self.f))

    def expand(self, t, v):
        """Data-space vector/matrix (2p+f, ...) -> solver layout."""
        dim = self.q * len(self.chain.ids[t]) + self.f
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


class Links:
    """Posterior covariance between any two seasons, one pair at a time.

    Follows from the block recursion: Cov(x_t, x_u) = -V_t Cov(x_{t+1}, x_u)
    for t < u. All pairs together would not fit in memory.
    """

    def __init__(self, sv: Solver, blocks: list[Block], covs, slopes, H):
        self.sv, self.covs, self.slopes = sv, covs, slopes
        self.Hi = None if H is None else np.linalg.inv(H)
        self.at = [np.r_[np.arange(len(b.pids)), len(ids) + np.arange(len(b.pids))]
                   for b, ids in zip(blocks, sv.chain.ids)]
        self.ratio = [np.ones(len(i)) for i in self.at]   # see combine()

    def pairs(self):
        """Yields (t, u, covariance) for t <= u, in per-possession units."""
        for u in range(len(self.at) - 1, -1, -1):
            C = self.covs[u][:, self.at[u]]
            for t in range(u, -1, -1):
                if t < u:
                    C = -(self.sv.V[t] @ C)
                out = C[self.at[t]]
                if self.Hi is not None:
                    out = out + self.slopes[t] @ self.Hi @ self.slopes[u].T
                yield t, u, out


BETA_SD = 0.03  # weak prior on box coefficients: 3 pts/100 per 1 sd of a stat


def fit(blocks: list[Block], hyper: Hyper, want_cov: bool | str = False,
        loosen: dict[int, float] | None = None) -> Fit:
    """Posterior means (and optionally covariances) given hyperparameters.

    ``want_cov="careers"`` also keeps what is needed to relate seasons.
    """
    sv = Solver(blocks, hyper, loosen)
    use_box = blocks[0].Z is not None
    ll = -0.5 * (sum(b.m.n * np.log(b.sigma2) + b.m.yy / b.sigma2 for b in blocks)
                 + sv.logdet - sv.prior_logdet)
    H = None
    if use_box:
        beta, gain, H = _fit_beta(sv, blocks)
        ll += gain
        # beta is learned cross-fitted, then applied to features from every game
        x = _residual_states(sv, blocks, beta)
    else:
        beta = None
        rhs = [sv.expand(t, b.m.b / b.sigma2) for t, b in enumerate(blocks)]
        x = sv.solve(rhs)
        ll += 0.5 * sum(r @ v for r, v in zip(rhs, x))

    out = Fit(hyper, [b.season for b in blocks], {}, {}, {}, {}, beta, loglik=float(ll),
              beta_def=beta)
    covs = sv.marginal_cov() if want_cov else None
    slopes = _rating_slopes(sv, blocks) if want_cov and use_box else None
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
        out.fixed[b.season] = x[t][sv.q * n:]
        if want_cov:
            i = np.r_[np.arange(p), n + np.arange(p)]
            c = covs[t][np.ix_(i, i)]
            if use_box:   # the box weights are themselves uncertain
                G = slopes[t]
                c = c + G @ np.linalg.solve(H, G.T)
            out.cov[b.season] = c
    if want_cov == "careers":
        out.links = Links(sv, blocks, covs, slopes, H)
    return out


def _rating_slopes(sv: Solver, blocks: list[Block]) -> list[np.ndarray]:
    """d(rating)/d(box weights): the direct effect of the features minus what
    the lineup results take back."""
    k = blocks[0].Z.shape[1]
    ZZ = [np.block([[b.Z, np.zeros_like(b.Z)], [np.zeros_like(b.Z), b.Z]]) for b in blocks]
    back = sv.solve([sv.expand(t, b.m.A[:, :2 * len(b.pids)] @ Z / b.sigma2)
                     for t, (b, Z) in enumerate(zip(blocks, ZZ))])
    out = []
    for t, (b, Z) in enumerate(zip(blocks, ZZ)):
        p, n = len(b.pids), len(sv.chain.ids[t])
        i = np.r_[np.arange(p), n + np.arange(p)]
        out.append(Z - back[t][i])
    assert out[0].shape[1] == 2 * k
    return out


def combine(offence: Fit, defence: Fit) -> Fit:
    """Offensive ratings from one fit, defensive ratings from another.

    Each side keeps the uncertainty of its own fit. The link between the two
    is not available from either alone; the offence fit's correlation is used.
    """
    from dataclasses import replace

    cov = {}
    for s, c in offence.cov.items():
        if s not in defence.cov:
            cov[s] = c
            continue
        p = len(c) // 2
        ratio = np.ones(2 * p)
        ratio[p:] = np.sqrt(np.diag(defence.cov[s])[p:] / np.diag(c)[p:])
        cov[s] = c * ratio[:, None] * ratio[None]
        if offence.links is not None:
            offence.links.ratio[offence.seasons.index(s)] = ratio
    return replace(offence, deff=defence.deff, box_def=defence.box_def, beta_def=defence.beta,
                   def_shift=defence.def_shift, cov=cov)


def _residual_states(sv: Solver, blocks: list[Block], beta: np.ndarray) -> list[np.ndarray]:
    """Posterior mean of the part of each player the features do not explain."""
    k = len(beta) // 2
    rhs = []
    for t, b in enumerate(blocks):
        prior = np.r_[b.Z @ beta[:k], b.Z @ beta[k:]]
        rhs.append(sv.expand(t, (b.m.b - b.m.A[:, :2 * len(b.pids)] @ prior) / b.sigma2))
    return sv.solve(rhs)


def _fit_beta(sv: Solver, blocks: list[Block]):
    """Generalised least squares for the box weights, players integrated out."""
    k2 = blocks[0].ZZ.shape[0]
    rhs = [sv.expand(t, np.column_stack([b.m.b, b.WZ]) / b.sigma2) for t, b in enumerate(blocks)]
    sol = sv.solve(rhs)
    sd = blocks[0].beta_sd if blocks[0].beta_sd is not None else np.full(k2, BETA_SD)
    H = sum(b.ZZ / b.sigma2 for b in blocks) + np.diag(1 / sd ** 2)
    g = sum(b.Zb / b.sigma2 for b in blocks)
    for r, x in zip(rhs, sol):
        H -= r[:, 1:].T @ x[:, 1:]
        g -= r[:, 1:].T @ x[:, 0]
    H = (H + H.T) / 2
    beta = np.linalg.solve(H, g)
    quad = sum(r[:, 0] @ x[:, 0] for r, x in zip(rhs, sol))
    ll = 0.5 * g @ beta - 0.5 * (np.linalg.slogdet(H)[1] + 2 * np.log(sd).sum()) + 0.5 * quad
    return beta, float(ll), H


def star_scales(blocks: list[Block], hyper: Hyper, nu: float = 5.0, rounds: int = 3,
                ) -> dict[int, float]:
    """How much looser than average each player's prior should be.

    The Gaussian prior says careers deviate from the box score by a similar
    amount for everyone. This replaces it with a Student-t (``nu`` degrees of
    freedom), fitted by EM as a per-player variance multiplier: phase one asks
    whose lineup results refuse to agree with their prior, phase two lets
    exactly those players off the leash and holds everyone else tighter.
    """
    scale: dict[int, float] = {}
    for _ in range(rounds):
        sv = Solver(blocks, hyper, scale or None)
        if blocks[0].Z is None:
            x = sv.solve([sv.expand(t, b.m.b / b.sigma2) for t, b in enumerate(blocks)])
        else:
            x = _residual_states(sv, blocks, _fit_beta(sv, blocks)[0])
        cov = sv.marginal_cov()
        S, F, Q = hyper.transition()
        Si, Qi, q = np.linalg.inv(S), np.linalg.inv(Q), sv.q
        quad: dict[int, float] = {}
        dof: dict[int, int] = {}
        for t in range(len(blocks)):
            n = len(sv.chain.ids[t])
            ix = np.arange(q)[:, None] * n + np.arange(n)
            m = x[t][ix]                                         # (q, n)
            C = cov[t][ix[:, None, :], ix[None, :, :]]           # (q, q, n)
            start = np.ones(n, bool)
            val = np.empty(n)
            if t > 0:
                i, j = sv.chain.links[t - 1]
                start[j] = False
                n0 = len(sv.chain.ids[t - 1])
                jx = np.arange(q)[:, None] * n0 + np.arange(n0)
                cross = -(sv.V[t - 1] @ cov[t])                  # Cov(x_{t-1}, x_t)
                P = cross[jx[:, None, i], ix[None, :, j]]        # (q, q, links)
                e = m[:, j] - F @ prev_m[:, i]
                E = (np.einsum("al,bl->abl", e, e) + C[:, :, j]
                     - np.einsum("ac,cbl->abl", F, P)
                     - np.einsum("ac,cbl->bal", F, P)
                     + np.einsum("ac,cdl,bd->abl", F, prev_C[:, :, i], F))
                val[j] = (np.einsum("ab,abl->l", Qi, E)
                          / hyper.drift_scale(sv.chain.ages[t - 1][i]))
            E = np.einsum("al,bl->abl", m, m) + C
            val[start] = np.einsum("ab,abl->l", Si, E)[start]
            for p, v in zip(sv.chain.ids[t], val):
                quad[int(p)] = quad.get(int(p), 0.0) + float(v)
                dof[int(p)] = dof.get(int(p), 0) + q
            prev_m, prev_C = m, C
        scale = {p: (nu + quad[p]) / (nu + dof[p]) for p in quad}
    return scale


CORE = ("sd_o", "sd_d", "corr", "rho_o", "rho_d")
_NAMES = CORE + ("young", "old", "trend_o", "trend_d", "phi")


def optimise(blocks: list[Block], start: Hyper | None = None, free: tuple[str, ...] = CORE,
             max_evals: int = 120, log=None) -> tuple[Hyper, float]:
    """Maximise the marginal likelihood over the named prior parameters."""
    from scipy.optimize import minimize

    v0 = (start or Hyper()).to_vec()
    ix = np.array([_NAMES.index(n) for n in free])
    evals = 0

    def nll(z):
        nonlocal evals
        evals += 1
        v = v0.copy()
        v[ix] = z
        if np.any(np.abs(v[[2, 3, 4, 9]]) > 4):
            return 1e12
        h = Hyper.from_vec(v)
        try:
            val = -fit(blocks, h).loglik
        except np.linalg.LinAlgError:
            return 1e12
        if log:
            log(f"{evals:3d} {-val:.2f} {h}")
        return val

    simplex = np.vstack([v0[ix]] + [v0[ix] + 0.25 * e for e in np.eye(len(ix))])
    res = minimize(nll, v0[ix], method="Nelder-Mead",
                   options=dict(initial_simplex=simplex, maxfev=max_evals, xatol=0.01, fatol=0.1))
    v = v0.copy()
    v[ix] = res.x
    return Hyper.from_vec(v), -float(res.fun)
