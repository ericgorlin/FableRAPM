"""Build the interactive page: a player list with switchable adjustments.

Every combination of switches is a real refit, computed here once and stored;
the page only looks results up. Output works from disk or any web server:

    index.html         the page
    data-tracking.js   2016-17 on, with tracking stats
    data-box.js        1996-97 on, box scores only (loaded when asked for)
"""

from __future__ import annotations

import json
import logging
import shutil
from dataclasses import replace
from importlib import resources
from pathlib import Path

import numpy as np

from .boxprior import CARRY
from .config import season_end_year
from .evaluate import OVERLAP, STAR_BOOST, Prepared, fit_model, playoff_ratings, uncertainty
from .luck import DEFENCE
from .model import Hyper
from .ratings import (
    LEARNED, LEARNED_NO_BOX, LEARNED_ONE_SEASON, LEARNED_ONE_SEASON_NO_BOX, VERSIONS, Version,
    built_seasons, load_prepared, load_ratings, results_dir,
)

logger = logging.getLogger(__name__)

SWITCHES = ["box", "years", "lead", "luck", "overlap"]     # bit 0, 1, 2, ...
MIN_POSS = 1000
MIN_POSS_CURRENT = 400      # for a season still being played
MIN_PLAYOFF_POSS = 100      # enough to be listed on its own


def switches(version: Version) -> list[str]:
    return SWITCHES + (["tracking"] if version.tracking else [])


def fit_setting(pr: Prepared, on: dict[str, bool], want_cov: bool = False):
    hyper: Hyper = {
        (True, True): LEARNED, (False, True): LEARNED_NO_BOX,
        (True, False): LEARNED_ONE_SEASON, (False, False): LEARNED_ONE_SEASON_NO_BOX,
    }[on["box"], on["years"]]
    return fit_model(replace(pr, tracking=on.get("tracking", False)), hyper, box=on["box"],
                     luck=DEFENCE if on["luck"] else None,
                     overlap=OVERLAP if on["overlap"] else 0.0, margin=on["lead"],
                     carry=CARRY if on["years"] else 0.0, want_cov=want_cov)


def build_data(data_dir: Path, version: Version, settings_wanted=None) -> dict:
    r = load_ratings(data_dir, version.name)
    seasons = sorted(r["season"].unique(), key=season_end_year)
    pr = load_prepared(data_dir, seasons, version)
    unfinished = [s.season for s in pr.seasons if not (s.games["phase"] == "playoffs").any()]
    floor = np.where(r["season"].isin(unfinished), MIN_POSS_CURRENT, MIN_POSS)
    playoff = (r["playoff_off_poss"] + r["playoff_def_poss"]) / 2
    r = r.assign(m=playoff, n=(r["off_poss"] + r["def_poss"]) / 2 - playoff)
    r = r[(r["n"] + r["m"] >= floor) | (r["m"] >= MIN_PLAYOFF_POSS)]
    r = r.sort_values(["season", "player_id"], ignore_index=True)
    people = r.groupby("player_id")["player"].last()
    pid_ix = {int(p): i for i, p in enumerate(people.index)}
    s_ix = {s: i for i, s in enumerate(seasons)}
    birth = dict(zip(pr.history.pids.tolist(), pr.history.birth.tolist()))
    where = {}
    for s in pr.seasons:
        rows = np.flatnonzero((r["season"] == s.season).to_numpy())
        where[s.season] = rows, np.searchsorted(s.pids[:s.n_real],
                                                r["player_id"].to_numpy()[rows])
    names, settings, spread = switches(version), [], {}
    milli = lambda v: np.round(1000 * v).astype(int).tolist()   # same digits as the csv
    for code in range(2 ** len(names)):
        on = {name: bool(code >> i & 1) for i, name in enumerate(names)}
        # error bars depend on which sources are used, hardly on the corrections
        source = on["box"] + 2 * on["years"]
        usual = all(v for k, v in on.items() if k not in ("box", "years"))
        f = fit_setting(pr, on, want_cov=usual)
        if usual:
            V, doubt = uncertainty(pr, f), np.zeros((3, 3, len(r)))
            for season, (rows, at) in where.items():
                doubt[:, :, rows] = V[season][:, :, at]
            spread[source] = np.round(100 * doubt).astype(int).tolist()
        extra = playoff_ratings(pr, f)
        o, d, po, pd_ = np.zeros((4, len(r)))
        for s in pr.seasons:
            rows, at = where[s.season]
            n = s.n_real
            lo = np.average(f.off[s.season][:n], weights=np.bincount(s.off.ravel(), minlength=n))
            ld = np.average(f.deff[s.season][:n], weights=np.bincount(s.deff.ravel(), minlength=n))
            o[rows], d[rows] = f.off[s.season][at] - lo, f.deff[s.season][at] - ld
            po[rows], pd_[rows] = extra[s.season][0][at] - lo, extra[s.season][1][at] - ld
        stars = np.zeros(len(r))
        for season, (rows, at) in where.items():
            stars[rows] = f.stardom[season][at]
        # playoff numbers are stored as differences, which are short
        settings.append({"o": milli(o), "d": milli(d), "po": milli(po - o), "pd": milli(pd_ - d),
                         "q": [[int(i), round(100 * float(stars[i]))]
                               for i in np.flatnonzero(stars)]})
        logger.info("%s: setting %d of %d done", version.name, code + 1, 2 ** len(names))

    findings = json.loads(
        resources.files(__package__).joinpath("findings.json").read_text(encoding="utf-8"))
    b = [birth.get(int(p), float("nan")) for p in people.index]
    return {
        "version": version.name,
        "seasons": seasons,
        "unfinished": [s_ix[s] for s in unfinished],
        "games": [int(len(s.games)) for s in pr.seasons],
        "players": people.tolist(),
        "ids": [int(p) for p in people.index],
        "minPoss": MIN_POSS,
        "minPossCurrent": MIN_POSS_CURRENT,
        "birth": [round(x, 1) if np.isfinite(x) else None for x in b],
        "rows": {
            "p": [pid_ix[int(p)] for p in r["player_id"]],
            "s": [s_ix[s] for s in r["season"]],
            "t": r["team"].tolist(),
            "n": r["n"].round().astype(int).tolist(),      # regular-season possessions
            "m": r["m"].round().astype(int).tolist(),      # playoff possessions
            # playoff result against expectation, and its standard error
            "x": (10 * r["playoff_result"].fillna(0)).round().astype(int).tolist(),
            "xe": (10 * r["playoff_result_se"].fillna(0)).round().astype(int).tolist(),
            "best": (1000 * r["p_best"]).round().astype(int).tolist(),
        },
        # [source][offence, defence, total][regular, covariance, playoff part]
        "var": [spread[i] for i in range(4)],
        "boost": list(STAR_BOOST),
        "minPlayoff": MIN_PLAYOFF_POSS,
        "switches": names,
        "settings": settings,
        "findings": findings,
    }


def write_explorer(data_dir: Path, out: Path | None = None,
                   versions: tuple[str, ...] = tuple(VERSIONS)) -> Path:
    out = out or results_dir(data_dir) / "explorer"
    out.mkdir(parents=True, exist_ok=True)
    if not built_seasons(data_dir):
        raise FileNotFoundError("Nothing is built yet. Run `fablerapm build` first.")
    for name in versions:
        data = build_data(data_dir, VERSIONS[name])
        (out / f"data-{name}.js").write_text(
            f"(window.DATA=window.DATA||{{}}).{name}="
            + json.dumps(data, separators=(",", ":"), ensure_ascii=False) + ";\n",
            encoding="utf-8")
    with resources.as_file(resources.files(__package__).joinpath("explorer.html")) as page:
        shutil.copyfile(page, out / "index.html")
    return out / "index.html"
