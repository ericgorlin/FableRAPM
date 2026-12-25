"""Build the interactive page: a player list with switchable adjustments.

Every combination of switches is a real refit of all seasons, computed here
once and stored; the page only looks results up. Output is two files that
work from disk or any web server:

    index.html   the page
    data.js      ratings under all 32 settings, plus test results
"""

from __future__ import annotations

import json
import logging
import shutil
from importlib import resources
from pathlib import Path

import numpy as np

from .boxprior import CARRY
from .config import season_end_year
from .evaluate import OVERLAP, Prepared, fit_model
from .luck import DEFENCE
from .model import Hyper
from .ratings import (
    LEARNED, LEARNED_NO_BOX, LEARNED_ONE_SEASON, LEARNED_ONE_SEASON_NO_BOX, built_seasons,
    load_prepared, load_ratings, results_dir,
)

logger = logging.getLogger(__name__)

SWITCHES = ["box", "years", "lead", "luck", "overlap"]     # bit 0, 1, 2, ...
MIN_POSS = 1000


def fit_setting(pr: Prepared, on: dict[str, bool], want_cov: bool = False):
    hyper: Hyper = {
        (True, True): LEARNED, (False, True): LEARNED_NO_BOX,
        (True, False): LEARNED_ONE_SEASON, (False, False): LEARNED_ONE_SEASON_NO_BOX,
    }[on["box"], on["years"]]
    return fit_model(pr, hyper, box=on["box"], luck=DEFENCE if on["luck"] else None,
                     overlap=OVERLAP if on["overlap"] else 0.0, margin=on["lead"],
                     carry=CARRY if on["years"] else 0.0, want_cov=want_cov)


def build_data(data_dir: Path) -> dict:
    r = load_ratings(data_dir)
    r = r[(r["off_poss"] + r["def_poss"]) / 2 >= MIN_POSS].copy()
    seasons = sorted(r["season"].unique(), key=season_end_year)
    people = (r.sort_values("season").groupby("player_id")["player"].last())
    pid_ix = {int(p): i for i, p in enumerate(people.index)}
    s_ix = {s: i for i, s in enumerate(seasons)}
    r = r.sort_values(["season", "player_id"], ignore_index=True)

    pr = load_prepared(data_dir, seasons)
    birth = dict(zip(pr.history.pids.tolist(), pr.history.birth.tolist()))
    n = len(r)
    where = {}
    for t, s in enumerate(pr.seasons):
        rows = np.flatnonzero((r["season"] == s.season).to_numpy())
        where[s.season] = rows, np.searchsorted(s.pids, r["player_id"].to_numpy()[rows])

    settings = []
    for code in range(2 ** len(SWITCHES)):
        on = {name: bool(code >> i & 1) for i, name in enumerate(SWITCHES)}
        f = fit_setting(pr, on)
        o, d = np.zeros(n), np.zeros(n)
        for s in pr.seasons:
            rows, at = where[s.season]
            wo = np.bincount(s.off.ravel(), minlength=len(s.pids))
            wd = np.bincount(s.deff.ravel(), minlength=len(s.pids))
            o[rows] = (f.off[s.season] - np.average(f.off[s.season], weights=wo))[at]
            d[rows] = (f.deff[s.season] - np.average(f.deff[s.season], weights=wd))[at]
        # thousandths, like ratings.csv, so both always round to the same tenth
        settings.append({"o": np.round(1000 * o).astype(int).tolist(),
                         "d": np.round(1000 * d).astype(int).tolist()})
        logger.info("setting %d of %d done", code + 1, 2 ** len(SWITCHES))

    findings = json.loads(resources.files(__package__).joinpath("findings.json").read_text(encoding="utf-8"))
    b = [birth.get(int(p), float("nan")) for p in people.index]
    return {
        "seasons": seasons,
        "players": people.tolist(),
        "ids": [int(p) for p in people.index],
        "minPoss": MIN_POSS,
        "birth": [round(x, 1) if np.isfinite(x) else None for x in b],
        "rows": {
            "p": [pid_ix[int(p)] for p in r["player_id"]],
            "s": [s_ix[s] for s in r["season"]],
            "t": r["team"].tolist(),
            "n": ((r["off_poss"] + r["def_poss"]) / 2).round().astype(int).tolist(),
            "sd": (10 * r["rapm_sd"]).round().astype(int).tolist(),
            "best": (1000 * r["p_best"]).round().astype(int).tolist(),
        },
        "switches": SWITCHES,
        "settings": settings,
        "findings": findings,
    }


def write_explorer(data_dir: Path, out: Path | None = None) -> Path:
    out = out or results_dir(data_dir) / "explorer"
    out.mkdir(parents=True, exist_ok=True)
    if not built_seasons(data_dir):
        raise FileNotFoundError("Nothing is built yet. Run `fablerapm build` first.")
    data = build_data(data_dir)
    (out / "data.js").write_text(
        "window.DATA=" + json.dumps(data, separators=(",", ":"), ensure_ascii=False) + ";\n",
        encoding="utf-8")
    with resources.as_file(resources.files(__package__).joinpath("explorer.html")) as page:
        shutil.copyfile(page, out / "index.html")
    return out / "index.html"
