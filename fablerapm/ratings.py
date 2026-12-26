"""Fit the model and turn posteriors into tables people can read."""

from __future__ import annotations

import json
import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from multiprocessing import get_context
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from .boxprior import FEATURES, FIRST_FULL_TRACKING, read_bio, read_debuts, read_tracking
from .build import is_built, load_names
from .careers import FULL_COLUMNS, FULL_NAMES, career_table, full_games, wins
from .config import FIRST_SEASON_END, season_end_year, season_str
from .dataset import FIXED, N_FOLDS, Season, load_season
from .evaluate import (
    PLAYOFF_LIFT, Prepared, blocks_for, cv_lambda, fit_model, plain, playoff_ratings,
    playoff_results, prepare, ridge, uncertainty,
)
from .model import Fit, Hyper, optimise

logger = logging.getLogger(__name__)

# Learned once on 1996-97..2025-26 by maximum marginal likelihood; a handful of
# numbers from seven million possessions barely move when a season is added.
# Refresh with `fablerapm fit --relearn`.
LEARNED = Hyper(sd_o=0.7376, sd_d=1.4306, corr=0.2337, rho_o=0.9288, rho_d=0.9105)
LEARNED_NO_BOX = Hyper(sd_o=2.5467, sd_d=2.1252, corr=0.1519, rho_o=0.8978, rho_d=0.9329)
LEARNED_ONE_SEASON = Hyper(sd_o=0.6433, sd_d=1.4117, corr=0.2515, rho_o=0.0, rho_d=0.0)
LEARNED_ONE_SEASON_NO_BOX = Hyper(sd_o=2.6565, sd_d=2.0379, corr=0.2187, rho_o=0.0, rho_d=0.0)


@dataclass(frozen=True)
class Version:
    """A self-contained set of ratings. Versions never share data: each is
    fitted only on seasons where everything it uses was recorded."""

    name: str
    first: int              # first season, end year
    tracking: bool
    label: str

    @property
    def file(self) -> str:
        return f"ratings_{self.name}.csv"


VERSIONS = {
    "tracking": Version("tracking", FIRST_FULL_TRACKING, True, "With tracking data"),
    "box": Version("box", FIRST_SEASON_END, False, "Box score only"),
}


def results_dir(data_dir: Path) -> Path:
    return data_dir / "results"


def built_seasons(data_dir: Path) -> list[str]:
    root = data_dir / "parsed"
    if not root.exists():
        return []
    return sorted((p.name for p in root.iterdir() if p.is_dir() and is_built(data_dir, p.name)),
                  key=season_end_year)


def load_prepared(data_dir: Path, seasons: list[str], version: Version,
                  workers: int = 4) -> Prepared:
    seasons = sorted((s for s in seasons if season_end_year(s) >= version.first),
                     key=season_end_year)
    if not seasons:
        raise ValueError(f"The {version.name} version starts in {season_str(version.first)}")
    ends = [season_end_year(s) for s in seasons]
    if ends != list(range(ends[0], ends[-1] + 1)):
        missing = sorted(set(range(ends[0], ends[-1] + 1)) - set(ends))
        raise ValueError("seasons must be consecutive; missing "
                         + ", ".join(season_str(y) for y in missing))
    with ProcessPoolExecutor(min(workers, len(seasons)), mp_context=get_context("spawn")) as ex:
        loaded = list(ex.map(load_season, [data_dir] * len(seasons), seasons))
    raw = data_dir / "raw"
    pr = prepare(loaded, first_seasons(data_dir), read_bio(raw / "rosters"),
                 read_tracking(raw) if version.tracking else None)
    return replace(pr, tracking=version.tracking)


def first_seasons(data_dir: Path) -> dict[int, int]:
    """First season each player appears in, over everything built on disk."""
    out: dict[int, int] = {}
    for s in built_seasons(data_dir):
        box = pd.read_parquet(data_dir / "parsed" / s / "box.parquet",
                              columns=["player_id", "off_poss"])
        for p in box.loc[box["off_poss"] > 0, "player_id"].unique():
            out.setdefault(int(p), season_end_year(s))
    return out


def debuts(data_dir: Path) -> dict[int, int]:
    """First NBA season (end year), from rosters or else from the games."""
    seen, listed = first_seasons(data_dir), read_debuts(data_dir / "raw" / "rosters")
    return {p: min(y, listed.get(p, y)) for p, y in seen.items()}


def main_teams(ratings: pd.DataFrame) -> pd.DataFrame:
    """player_id -> the team he played most for, and all of them in order."""
    r = ratings.assign(n=ratings["off_poss"] + ratings["def_poss"])
    r = r[r["n"] > 0]
    by = r.groupby(["player_id", "team"])["n"].sum().reset_index().sort_values("n", kind="stable")
    return pd.DataFrame({
        "team": by.groupby("player_id")["team"].last(),
        "teams": r.groupby("player_id")["team"].agg(lambda t: " ".join(dict.fromkeys(t))),
    }).reset_index()


def _centred(off, deff, cov, w_o, w_d):
    """Express ratings relative to the average player on the floor.

    Adding a constant to every attacker and subtracting it from the intercept
    changes nothing observable, so the overall level is a convention, and its
    uncertainty has to be projected out of the covariance too.
    """
    p = len(off)
    w_o, w_d = w_o / w_o.sum(), w_d / w_d.sum()
    off, deff = off - w_o @ off, deff - w_d @ deff
    W = np.zeros((2 * p, 2))
    W[:p, 0], W[p:, 1] = w_o, w_d
    one = np.zeros((2 * p, 2))
    one[:p, 0], one[p:, 1] = 1, 1
    CW = cov @ W
    cov = cov - one @ CW.T - CW @ one.T + one @ (W.T @ CW) @ one.T
    return off, deff, cov


def table(pr: Prepared, f: Fit, names: dict[int, str], draws: int = 4000,
          seed: int = 0) -> pd.DataFrame:
    """One row per player-season."""
    rng = np.random.default_rng(seed)
    in_playoffs = playoff_ratings(pr, f)
    spread, results = uncertainty(pr, f), playoff_results(pr, f)
    frames = []
    for t, s in enumerate(pr.seasons):
        p, both = s.n_real, len(s.pids)
        n_o = np.bincount(s.off.ravel(), minlength=p).astype(float)
        n_d = np.bincount(s.deff.ravel(), minlength=p).astype(float)
        full = f.cov[s.season] * 1e4
        real = np.r_[np.arange(p), both + np.arange(p)]
        o, d, cov = _centred(f.off[s.season][:p], f.deff[s.season][:p],
                             full[np.ix_(real, real)], n_o, n_d)
        level_o = np.average(f.off[s.season][:p], weights=n_o)
        level_d = np.average(f.deff[s.season][:p], weights=n_d)
        po_o, po_d = in_playoffs[s.season][0] - level_o, in_playoffs[s.season][1] - level_d
        V = spread[s.season]
        po_var = V[:, 0] + 2 * V[:, 1] + V[:, 2]
        boost = PLAYOFF_LIFT[0] * f.edge[s.season], PLAYOFF_LIFT[1] * f.edge[s.season]
        var_o, var_d = np.diag(cov)[:p], np.diag(cov)[p:]
        cod = np.diag(cov[:p, p:])
        cov_sum = cov[:p, :p] + cov[p:, p:] + cov[:p, p:] + cov[p:, :p]

        # probability of being the league's best among regulars
        season_games = 2 * (s.games["phase"] == "regular").sum() / s.games["home"].nunique()
        reg = np.flatnonzero((n_o + n_d) / 2 >= 25 * season_games)
        best = np.zeros(p)
        if len(reg):
            c = cov_sum[np.ix_(reg, reg)]
            L = np.linalg.cholesky((c + c.T) / 2 + 1e-9 * np.eye(len(reg)))
            sims = (o + d)[reg] + rng.standard_normal((draws, len(reg))) @ L.T
            best[reg] = np.bincount(sims.argmax(1), minlength=len(reg)) / draws

        # the classic single-season estimate, for comparison
        fm = [plain(s, x) for x in pr.folds[t]]
        m = fm[0]
        for k in range(1, N_FOLDS):
            m = m + fm[k]
        lam = cv_lambda(fm)
        w = 100 * ridge(m.A, m.b, lam)
        raw_o = w[:p] - np.average(w[:p], weights=n_o)
        raw_d = w[p:2 * p] - np.average(w[p:2 * p], weights=n_d)

        box = s.box
        tm = (box.assign(n=box["off_poss"] + box["def_poss"])
              .groupby(["player_id", "team_id"])["n"].sum().reset_index()
              .sort_values("n").drop_duplicates("player_id", keep="last")
              .set_index("player_id")["team_id"])
        bo = f.box_off[s.season][:p] if f.box_off else None
        bd = f.box_def[s.season][:p] if f.box_def else None
        ids = s.pids[:p]
        frames.append(pd.DataFrame({
            "season": s.season, "player_id": ids,
            "player": [names.get(int(q), f"Player {q}") for q in ids],
            "team": [team_abbr(int(tm.get(q, 0)), season_end_year(s.season)) for q in ids],
            "games": box[box["off_poss"] + box["def_poss"] > 0].groupby("player_id")["game_id"]
            .nunique().reindex(ids).fillna(0).astype(int).to_numpy(),
            "off_poss": n_o.astype(int), "def_poss": n_d.astype(int),
            "orapm": o, "drapm": d, "rapm": o + d,
            "orapm_sd": np.sqrt(var_o), "drapm_sd": np.sqrt(var_d),
            "rapm_sd": np.sqrt(var_o + var_d + 2 * cod),
            "p_best": best,
            "playoff_orapm": po_o, "playoff_drapm": po_d, "playoff_rapm": po_o + po_d,
            "playoff_orapm_sd": np.sqrt(po_var[0]), "playoff_drapm_sd": np.sqrt(po_var[1]),
            "playoff_rapm_sd": np.sqrt(po_var[2]),
            # regular and playoff ratings share most of their error; needed to
            # put a +/- on any mix of the two
            "playoff_orapm_cov": V[0, 0] + V[0, 1], "playoff_drapm_cov": V[1, 0] + V[1, 1],
            "playoff_rapm_cov": V[2, 0] + V[2, 1],
            "playoff_lift": boost[0] + boost[1],
            "playoff_record": po_o + po_d - o - d - boost[0] - boost[1],
            "playoff_result": results[s.season][0], "playoff_result_se": results[s.season][1],
            "playoff_off_poss": np.bincount(s.off[s.playoffs].ravel(), minlength=p),
            "playoff_def_poss": np.bincount(s.deff[s.playoffs].ravel(), minlength=p),
            "box_orapm": (bo - np.average(bo, weights=n_o)) if bo is not None else np.nan,
            "box_drapm": (bd - np.average(bd, weights=n_d))
            if bo is not None else np.nan,
            "plain_orapm": raw_o, "plain_drapm": raw_d, "plain_rapm": raw_o + raw_d,
            "points_added": o * n_o / 100 + d * n_d / 100,
            **dict(zip(FULL_NAMES, full_games(s)[FULL_COLUMNS].to_numpy().T)),
        }))
    return pd.concat(frames, ignore_index=True)


def fit_ratings(data_dir: Path, version: Version, seasons: list[str] | None = None,
                relearn: bool = False, box: bool = True) -> tuple[pd.DataFrame, dict]:
    seasons = seasons or built_seasons(data_dir)
    if not seasons:
        raise FileNotFoundError("Nothing is built yet. Run `fablerapm build` first.")
    pr = load_prepared(data_dir, seasons, version)
    hyper = LEARNED if box else LEARNED_NO_BOX
    if relearn:
        hyper, _ = optimise(blocks_for(pr, box=box), hyper, log=logger.info)
    f = fit_model(pr, hyper, box=box, want_cov="careers")
    names = load_names(data_dir, seasons)
    ratings = table(pr, f, names)
    meta = {
        "seasons": [s.season for s in pr.seasons],
        "possessions": int(sum(s.n for s in pr.seasons)),
        "games": int(sum(len(s.games) for s in pr.seasons)),
        "hyperparameters": asdict(hyper),
        "log_likelihood": f.loglik,
        "fixed_effects_per_100": {
            s: {k: round(100 * float(v), 3) for k, v in zip(FIXED, f.fixed[s])}
            for s in f.seasons},
    }
    if f.beta is not None:
        k = len(FEATURES)
        meta["box_weights_per_100"] = {
            n: {"offence": round(100 * float(f.beta[i]), 3),
                "defence": round(100 * float(f.beta_def[k + i]), 3)}
            for i, n in enumerate(FEATURES)}
    out = results_dir(data_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = version.name if box else "nobox"
    ratings.to_csv(out / f"ratings_{name}.csv", index=False, float_format="%.3f",
                   encoding="utf-8")
    careers = career_table(pr, f, names, debuts(data_dir), main_teams(ratings))
    careers.to_csv(out / f"careers_{name}.csv", index=False, float_format="%.3f",
                   encoding="utf-8")
    (out / f"model_{name}.json").write_text(json.dumps(meta, indent=1))
    return ratings, meta


_TEAMS = {
    1610612737: "ATL", 1610612738: "BOS", 1610612739: "CLE", 1610612740: "NOP",
    1610612741: "CHI", 1610612742: "DAL", 1610612743: "DEN", 1610612744: "GSW",
    1610612745: "HOU", 1610612746: "LAC", 1610612747: "LAL", 1610612748: "MIA",
    1610612749: "MIL", 1610612750: "MIN", 1610612751: "BKN", 1610612752: "NYK",
    1610612753: "ORL", 1610612754: "IND", 1610612755: "PHI", 1610612756: "PHX",
    1610612757: "POR", 1610612758: "SAC", 1610612759: "SAS", 1610612760: "OKC",
    1610612761: "TOR", 1610612762: "UTA", 1610612763: "MEM", 1610612764: "WAS",
    1610612765: "DET", 1610612766: "CHA",
}


def team_abbr(team_id: int, end_year: int) -> str:
    """Team abbreviation as it was in that season."""
    if team_id == 1610612740:
        return "NOH" if end_year <= 2005 or 2008 <= end_year <= 2013 else (
            "NOK" if end_year <= 2007 else "NOP")
    moves = {1610612751: (2012, "NJN"), 1610612760: (2008, "SEA"), 1610612763: (2001, "VAN"),
             1610612764: (1997, "WSB")}
    if team_id in moves and end_year <= moves[team_id][0]:
        return moves[team_id][1]
    return _TEAMS.get(team_id, "?")


def mixed(r: pd.DataFrame, weight: float, sure: float | None = None) -> pd.DataFrame:
    """Ratings with the playoffs counted for ``weight`` (0 to 1).

    Returns orapm, drapm, rapm and their sds; with ``sure`` (0.5 to 1) also
    ``*_floor``: the level we are that sure he beats.
    """
    out = r.copy()
    for m in ("orapm", "drapm", "rapm"):
        out[m] = (1 - weight) * r[m] + weight * r[f"playoff_{m}"]
        var = ((1 - weight) ** 2 * r[f"{m}_sd"] ** 2 + weight ** 2 * r[f"playoff_{m}_sd"] ** 2
               + 2 * weight * (1 - weight) * r[f"playoff_{m}_cov"])
        out[f"{m}_sd"] = np.sqrt(var)
        if sure is not None:
            out[f"{m}_floor"] = out[m] - NormalDist().inv_cdf(sure) * out[f"{m}_sd"]
    return out


def season_wins(r: pd.DataFrame, games: str = "both", per_game: bool = False) -> pd.DataFrame:
    """``careers.wins`` for the per-season table."""
    playoffs = (r["playoff_off_poss"] + r["playoff_def_poss"]) / 2
    return wins(r.assign(poss=(r["off_poss"] + r["def_poss"]) / 2 - playoffs,
                         playoff_poss=playoffs), games, per_game)


def load_careers(data_dir: Path, version: str = "tracking") -> pd.DataFrame:
    path = results_dir(data_dir) / f"careers_{version}.csv"
    if not path.exists():
        raise FileNotFoundError("No career ratings yet. Run `fablerapm fit` first.")
    return pd.read_csv(path, encoding="utf-8")


def load_ratings(data_dir: Path, version: str = "tracking") -> pd.DataFrame:
    """``version``: tracking, box, or nobox (written by `fit --no-box`)."""
    path = results_dir(data_dir) / f"ratings_{version}.csv"
    if not path.exists():
        cmd = "fablerapm fit" + (" --no-box" if version == "nobox" else "")
        raise FileNotFoundError(f"No {version} ratings yet. Run `{cmd}` first.")
    return pd.read_csv(path, encoding="utf-8")
