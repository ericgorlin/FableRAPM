"""Box-score features for the prior, built from our own play-by-play.

Box stats say roughly how good a player is; lineup results say the rest. The
features here feed the *mean* of each player's prior. Because they come from
the same events as the possessions, they respect the same lineup accounting,
exist for all 30 seasons, and can be recomputed on any subset of games --
which is what makes honest hold-outs and cross-fitting possible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# (name, numerator, which possessions it is a rate over)
RATES = [
    ("fg2m", lambda b: b.fg2m, "off"),
    ("fg2x", lambda b: b.fg2a - b.fg2m, "off"),
    ("fg3m", lambda b: b.fg3m, "off"),
    ("fg3x", lambda b: b.fg3a - b.fg3m, "off"),
    ("ftm", lambda b: b.ftm, "off"),
    ("ftx", lambda b: b.fta - b.ftm, "off"),
    ("rima", lambda b: b.rima, "off"),
    ("ast2", lambda b: b.ast - b.ast3, "off"),
    ("ast3", lambda b: b.ast3, "off"),
    ("astd", lambda b: b.astd, "off"),
    ("oreb", lambda b: b.oreb, "off"),
    ("tov", lambda b: b.tov, "off"),
    ("dreb", lambda b: b.dreb, "def"),
    ("stl", lambda b: b.stl, "def"),
    ("blk", lambda b: b.blk, "def"),
    ("pf", lambda b: b.pf, "def"),
    ("ofd", lambda b: b.ofd, "def"),
]
ROLE = ["poss_per_game", "poss_share", "share_games"]
EXPERIENCE = ["exp_0", "exp_1", "exp_2", "exp_3_5", "exp_11_14", "exp_15plus"]
CROSS = [("usage_x_ast", "usage", "ast"), ("usage_sq", "usage", "usage")]
FEATURES = [r[0] for r in RATES] + ROLE + EXPERIENCE + [c[0] for c in CROSS]


def shrink_rate(count: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Gamma-Poisson empirical Bayes: z-scores of shrunken per-possession rates.

    The amount of shrinkage is estimated per stat: between-player variance is
    what is left of the observed spread after subtracting counting noise.
    """
    ok = n > 0
    mean = count.sum() / max(n.sum(), 1.0)
    if mean <= 0:
        return np.zeros(len(n))
    rate = np.where(ok, count / np.maximum(n, 1.0), mean)
    var = np.average((rate - mean) ** 2 - mean / np.maximum(n, 1.0), weights=np.maximum(n, 1e-9))
    var = max(var, (0.05 * mean) ** 2)
    k = mean / var
    return ((count + k * mean) / (n + k) - mean) / np.sqrt(var)


def player_features(box: pd.DataFrame, pids: np.ndarray, season_end: int,
                    first_season: dict[int, int], n_games: int) -> np.ndarray:
    """(len(pids), len(FEATURES)) matrix from player-game rows.

    ``n_games``: games the rows were drawn from (league-wide), so that role
    features mean the same thing for a full season and for a training split.
    """
    cols = ["off_poss", "def_poss", "fg2a", "fg2m", "fg3a", "fg3m", "rima", "fta", "ftm",
            "oreb", "dreb", "ast", "ast3", "astd", "stl", "blk", "tov", "pf", "ofd"]
    pos = np.searchsorted(pids, box["player_id"].to_numpy())
    pos_ok = (pos < len(pids)) & (pids[np.minimum(pos, len(pids) - 1)] == box["player_id"].to_numpy())
    p = pos[pos_ok]
    tot = {c: np.bincount(p, weights=box[c].to_numpy(float)[pos_ok], minlength=len(pids))
           for c in cols}
    played = (box["off_poss"].to_numpy() + box["def_poss"].to_numpy() > 0)[pos_ok]
    gp = np.bincount(p, weights=played.astype(float), minlength=len(pids))
    b = pd.DataFrame(tot)
    n_off, n_def = tot["off_poss"], tot["def_poss"]

    out = {}
    for name, fn, side in RATES:
        out[name] = shrink_rate(np.asarray(fn(b), float), n_off if side == "off" else n_def)
    out["usage"] = shrink_rate((b.fg2a + b.fg3a + 0.44 * b.fta + b.tov).to_numpy(), n_off)
    out["ast"] = shrink_rate(b.ast.to_numpy(), n_off)

    poss = (n_off + n_def) / 2
    team_games = 2 * n_games / 30
    per_game = poss / np.maximum(gp, 1.0)
    # a few garbage minutes should not read as a real role
    out["poss_per_game"] = (per_game * gp / (gp + 5) - 35) / 20
    out["poss_share"] = np.log1p(poss / team_games) - 3.0
    out["share_games"] = gp / team_games - 0.7

    first = np.array([first_season.get(int(q), season_end) for q in pids])
    exp = season_end - first
    # players already active when the data starts have unknown experience;
    # treat them as veterans of that length plus an unknown head start
    known = first > min(first_season.values(), default=0)
    exp = np.where(known, exp, exp + 4)
    for name, hit in zip(EXPERIENCE, [exp == 0, exp == 1, exp == 2, (exp >= 3) & (exp <= 5),
                                      (exp >= 11) & (exp <= 14), exp >= 15]):
        out[name] = hit.astype(float)
    for name, a, c in CROSS:
        out[name] = out[a] * out[c]
    return np.column_stack([out[f] for f in FEATURES])
