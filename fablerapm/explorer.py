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
from .careers import (
    FULL_NAMES, MIN_CAREER, MIN_SEASON, PEAK_YEARS, POINTS_PER_WIN, REPLACEMENT, all_spans,
    career_variances, combine_seasons, possessions, season_parts,
)
from .config import season_end_year
from .evaluate import OVERLAP, PLAYOFF_LIFT, Prepared, fit_model, playoff_ratings, uncertainty
from .luck import DEFENCE
from .model import Hyper
from .ratings import (
    LEARNED, LEARNED_NO_BOX, LEARNED_ONE_SEASON, LEARNED_ONE_SEASON_NO_BOX, VERSIONS, Version,
    built_seasons, debuts, load_prepared, load_ratings, main_teams, results_dir,
)

logger = logging.getLogger(__name__)

SWITCHES = ["box", "years", "lead", "luck", "overlap"]     # bit 0, 1, 2, ...
MIN_POSS = MIN_SEASON
MIN_POSS_CURRENT = 400      # for a season still being played
MIN_PLAYOFF_POSS = 100      # enough to be listed on its own


def switches(version: Version) -> list[str]:
    return SWITCHES + (["tracking"] if version.tracking else [])


def fit_setting(pr: Prepared, on: dict[str, bool], want_cov: bool | str = False):
    hyper: Hyper = {
        (True, True): LEARNED, (False, True): LEARNED_NO_BOX,
        (True, False): LEARNED_ONE_SEASON, (False, False): LEARNED_ONE_SEASON_NO_BOX,
    }[on["box"], on["years"]]
    return fit_model(replace(pr, tracking=on.get("tracking", False)), hyper, box=on["box"],
                     luck=DEFENCE if on["luck"] else None,
                     overlap=OVERLAP if on["overlap"] else 0.0, margin=on["lead"],
                     carry=CARRY if on["years"] else 0.0, want_cov=want_cov)


def build_data(data_dir: Path, version: Version, settings_wanted=None) -> dict:
    r = every = load_ratings(data_dir, version.name)
    seasons = sorted(r["season"].unique(), key=season_end_year)
    pr = load_prepared(data_dir, seasons, version)
    unfinished = [s.season for s in pr.seasons if not (s.games["phase"] == "playoffs").any()]
    floor = np.where(r["season"].isin(unfinished), MIN_POSS_CURRENT, MIN_POSS)
    playoff = (r["playoff_off_poss"] + r["playoff_def_poss"]) / 2
    r = r.assign(m=playoff, n=(r["off_poss"] + r["def_poss"]) / 2 - playoff)
    r = r[(r["n"] + r["m"] >= floor) | (r["m"] >= MIN_PLAYOFF_POSS)]
    r = r.sort_values(["season", "player_id"], ignore_index=True)
    span = possessions(pr)
    listed = span.pids[span.n.sum(1) + span.m.sum(1) >= MIN_CAREER]
    people = every[every["player_id"].isin(np.union1d(r["player_id"], listed))]
    people = people.groupby("player_id")["player"].last()
    pid_ix = {int(p): i for i, p in enumerate(people.index)}
    s_ix = {s: i for i, s in enumerate(seasons)}
    birth = dict(zip(pr.history.pids.tolist(), pr.history.birth.tolist()))
    where = {}
    for s in pr.seasons:
        rows = np.flatnonzero((r["season"] == s.season).to_numpy())
        where[s.season] = rows, np.searchsorted(s.pids[:s.n_real],
                                                r["player_id"].to_numpy()[rows])
    names, spread = switches(version), {}
    milli = lambda v: np.round(1000 * v).astype(int).tolist()   # same digits as the csv
    everything = 2 ** len(names) - 1
    settings, career_settings, career_spread = [None] * (everything + 1), [None] * (everything + 1), {}
    at_c = np.searchsorted(span.pids, listed)
    spans = None
    # the recommended setting goes first: it decides which years were his best
    for code in range(everything, -1, -1):
        on = {name: bool(code >> i & 1) for i, name in enumerate(names)}
        # error bars depend on which sources are used, hardly on the corrections
        source = on["box"] + 2 * on["years"]
        usual = all(v for k, v in on.items() if k not in ("box", "years"))
        f = fit_setting(pr, on, want_cov="careers" if usual else False)
        if usual:
            V, doubt = uncertainty(pr, f), np.zeros((3, 3, len(r)))
            for season, (rows, at) in where.items():
                doubt[:, :, rows] = V[season][:, :, at]
            spread[source] = np.round(100 * doubt).astype(int).tolist()
        parts = season_parts(pr, f, span)
        if spans is None:
            spans = all_spans(span, parts)
        if usual:
            career_spread[source] = [np.round(1000 * v[:, :, at_c]).astype(int).tolist()
                                     for v in career_variances(pr, f, spans)]
            f.links = None        # large
        career_settings[code] = [[milli(x) for x in combine_seasons(sp, parts)[at_c].T]
                                 for sp in spans]
        extra = playoff_ratings(pr, f)
        o, d, po, pd_ = np.zeros((4, len(r)))
        for s in pr.seasons:
            rows, at = where[s.season]
            n = s.n_real
            lo = np.average(f.off[s.season][:n], weights=np.bincount(s.off.ravel(), minlength=n))
            ld = np.average(f.deff[s.season][:n], weights=np.bincount(s.deff.ravel(), minlength=n))
            o[rows], d[rows] = f.off[s.season][at] - lo, f.deff[s.season][at] - ld
            po[rows], pd_[rows] = extra[s.season][0][at] - lo, extra[s.season][1][at] - ld
        lift = np.zeros(len(r))
        for season, (rows, at) in where.items():
            lift[rows] = f.edge[season][at]
        # playoff numbers are stored as differences, which are short
        settings[code] = {"o": milli(o), "d": milli(d), "po": milli(po - o), "pd": milli(pd_ - d),
                         "q": milli(sum(PLAYOFF_LIFT) * lift)}
        logger.info("%s: %d of %d settings to go", version.name, code, everything + 1)

    findings = json.loads(
        resources.files(__package__).joinpath("findings.json").read_text(encoding="utf-8"))
    whole = every.groupby("player_id")[FULL_NAMES].sum().reindex(listed)
    began, teams = debuts(data_dir), main_teams(every).set_index("player_id")
    first_year = season_end_year(seasons[0])

    def years(sp):
        played = (sp.n + sp.m > 0)[at_c]
        return {"n": sp.n.sum(1)[at_c].round().astype(int).tolist(),
                "m": sp.m.sum(1)[at_c].round().astype(int).tolist(),
                "a": played.argmax(1).tolist(),
                "b": (played.shape[1] - 1 - played[:, ::-1].argmax(1)).tolist(),
                "k": played.sum(1).tolist(), "km": (sp.m > 0).sum(1)[at_c].tolist()}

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
            # games he finished, and the possessions in them: [regular, playoffs]
            "g": [r[c].astype(int).tolist() for c in ("full_games", "full_playoff_games")],
            "gn": [(2 * r[c]).astype(int).tolist() for c in ("full_poss", "full_playoff_poss")],
            "best": (1000 * r["p_best"]).round().astype(int).tolist(),
        },
        # [source][offence, defence, total][regular, covariance, playoff part]
        "var": [spread[i] for i in range(4)],
        "minPlayoff": MIN_PLAYOFF_POSS,
        "careers": {
            "p": [pid_ix[int(p)] for p in listed],
            "g": [whole[c].astype(int).tolist() for c in ("full_games", "full_playoff_games")],
            "gn": [(2 * whole[c]).astype(int).tolist() for c in ("full_poss", "full_playoff_poss")],
            "t": teams["team"].reindex(listed).tolist(),
            "ts": teams["teams"].reindex(listed).tolist(),
            "cut": [int(began.get(int(p), 9999) < first_year) for p in listed],
            "spans": [years(sp) for sp in spans],    # see careers.SPANS
            "which": [np.flatnonzero(x).tolist() for x in (spans[3].n + spans[3].m > 0)[at_c]],
            "var": [career_spread[i] for i in range(4)],         # [source][span], x 1000
            "settings": career_settings,                         # [code][span][o, d, po, pd]
            "minPoss": MIN_CAREER, "peakYears": PEAK_YEARS,
            "replacement": list(REPLACEMENT), "perWin": POINTS_PER_WIN,
        },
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
