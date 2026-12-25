"""Is a lineup the sum of its parts? A test that is not fooled by shrinkage.

The naive approach -- add nonlinear terms to the regression and look at their
coefficients -- is badly biased: ridge under-predicts talented lineups, so any
feature that tracks talent soaks up the shortfall and looks like synergy.

The way out is to test on games the ratings never saw. If the additive model
is right, the posterior mean is an unbiased predictor of a held-out possession
*given the training data*. Then no function of the training data -- squares,
products, star counts -- can correlate with the held-out residual. So:

    residual on held-out games  ~  nonlinear functions of trained ratings

has coefficients of zero under additivity, and a non-zero one is evidence
about basketball, not about regularisation. ``simulate`` checks that claim by
running the same pipeline on worlds that are additive by construction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .boxprior import FEATURES
from .dataset import FIXED, N_FOLDS, Season
from .evaluate import Prepared, blocks_for, fit_model, predict, with_response
from .luck import DEFENCE
from .model import Hyper, fit

SKILLS = {  # lineup totals of these box skills (z-scores), offence and defence
    "off": {"creation": ["ast2", "ast3"], "shooting": ["fg3m", "fg3x"],
            "scoring load": ["fg2m", "fg2x", "fg3m", "fg3x", "ftm", "tov"],
            "off. rebounding": ["oreb"]},
    "def": {"rim protection": ["blk"], "steals": ["stl"], "def. rebounding": ["dreb"]},
}
PAIRS = [("creation", "shooting"), ("shooting", "off. rebounding"),
         ("creation", "scoring load")]


def _features(s: Season, rows, off, deff, Z) -> tuple[np.ndarray, list[str]]:
    O, D = off[s.off[rows]].sum(1), deff[s.deff[rows]].sum(1)
    cols, names = [], []
    zc = lambda v: (v - v.mean()) / v.std()
    zo, zd = zc(O), zc(D)
    top = np.sort(off[s.off[rows]], axis=1)[:, -2:]
    lin = {}
    for side, skills in SKILLS.items():
        lu = s.off[rows] if side == "off" else s.deff[rows]
        for name, parts in skills.items():
            v = sum(Z[:, FEATURES.index(p)] for p in parts)
            lin[name] = zc(v[lu].sum(1))
    for n, v in [("offence total", zo), ("defence total", zd)] + list(lin.items()):
        cols.append(v)
        names.append(n)
    n_lin = len(cols)
    quad = [("offence squared", zo * zo - 1), ("defence squared", zd * zd - 1),
            ("offence x defence", zo * zd), ("two best scorers", zc(top.prod(1)))]
    quad += [(f"{n} squared", v * v - 1) for n, v in lin.items()]
    quad += [(f"{a} x {b}", lin[a] * lin[b]) for a, b in PAIRS]
    for n, v in quad:
        cols.append(v)
        names.append(n)
    return np.column_stack(cols), names, n_lin


def run(pr: Prepared, hyper: Hyper, responses: list[np.ndarray] | None = None,
        n_bins: int = 20) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Regress held-out residuals on nonlinear lineup terms.

    Returns (coefficient table, calibration-by-lineup-strength table, raw
    per-fold coefficients). Coefficients are points per 100 possessions per
    standard deviation (or squared standard deviation) of the lineup total.
    Each nonlinear term is tested on its own, next to all the linear terms.
    """
    XtX = Xty = None
    yy = 0.0
    n = 0
    preds, resid, side = [], [], []
    for k in range(N_FOLDS):
        f = fit_model(pr, hyper, hold=k, luck=None if responses else DEFENCE, overlap=0.0)
        for t, s in enumerate(pr.seasons):
            rows = np.flatnonzero(s.fold == k)
            y = (responses[t] if responses else s.y)[rows]
            r = 100 * (y - predict(s, rows, f.off[s.season], f.deff[s.season], f.fixed[s.season]))
            F, names, n_lin = _features(s, rows, f.off[s.season], f.deff[s.season],
                                       pr.feature(t, (k,)))
            G = np.column_stack([s.fixed[rows], F])
            G -= G.mean(0)           # absorbs season-level drift
            r = r - r.mean()
            if XtX is None:
                XtX, Xty = np.zeros((G.shape[1],) * 2), np.zeros(G.shape[1])
            XtX += G.T @ G
            Xty += G.T @ r
            yy += r @ r
            n += len(r)
            o = f.off[s.season][s.off[rows]].sum(1)
            d = f.deff[s.season][s.deff[rows]].sum(1)
            preds.append(np.column_stack([o - np.mean(o), d - np.mean(d)]).astype(np.float32))
            resid.append(r.astype(np.float32))
    f0 = len(FIXED)
    base = list(range(1, f0 + n_lin))
    sig2 = yy / n
    out = []
    for j, name in enumerate(names):
        c = f0 + j
        idx = base if c in base else base + [c]
        inv = np.linalg.inv(XtX[np.ix_(idx, idx)])
        b = inv @ Xty[idx]
        i = idx.index(c)
        se = np.sqrt(sig2 * inv[i, i])
        out.append({"term": name, "kind": "linear" if c in base else "nonlinear",
                    "coef": b[i], "se": se, "z": b[i] / se})
    P, R = np.concatenate(preds), np.concatenate(resid)
    cal = []
    for j, lab in enumerate(["offence", "defence"]):
        q = np.quantile(P[:, j], np.linspace(0, 1, n_bins + 1))
        b = np.clip(np.searchsorted(q, P[:, j], side="right") - 1, 0, n_bins - 1)
        cnt = np.bincount(b, minlength=n_bins)
        cal.append(pd.DataFrame({
            "side": lab, "predicted": np.bincount(b, P[:, j]) / cnt,
            "residual": np.bincount(b, R) / cnt, "se": np.sqrt(sig2 / cnt), "n": cnt}))
    return pd.DataFrame(out), pd.concat(cal, ignore_index=True), P


def simulate(pr: Prepared, hyper: Hyper, seed: int) -> pd.DataFrame:
    """The same test in an additive world: fitted model + pure noise."""
    rng = np.random.default_rng(seed)
    f = fit(blocks_for(pr, box=True), hyper)
    ys = []
    for s in pr.seasons:
        mu = predict(s, slice(None), f.off[s.season], f.deff[s.season], f.fixed[s.season])
        # resample real residuals so the noise has the right (lumpy) shape
        e = s.y - mu
        ys.append(mu + rng.permutation(e))
    return run(with_response(pr, ys), hyper, responses=ys)[0]
