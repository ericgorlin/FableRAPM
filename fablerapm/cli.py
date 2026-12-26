"""Command line.

    fablerapm download   fetch raw play-by-play (about 350 MB for all 30 seasons)
    fablerapm build      parse it into possessions
    fablerapm validate   check the parse against official NBA box scores
    fablerapm fit        fit the model, write data/results/ratings_*.csv
    fablerapm top        best players of a season (--games both, --lower-bound 10)
    fablerapm careers    best careers: average, best five years, or wins added
    fablerapm player     one player's career
    fablerapm matchup    what two lineups should do to each other
    fablerapm evaluate   compare rating methods on games they never saw
    fablerapm explorer   write the interactive web page
    fablerapm update     refresh the season in progress and refit
    fablerapm all        download + build + validate + fit + explorer
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    LAST_MIRROR_END, current_season_end_year, default_data_dir, parse_seasons, season_end_year,
    season_str,
)

logger = logging.getLogger("fablerapm")


def _plain(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return " ".join(re.sub(r"[.'\u2018\u2019]", "", s).replace("-", " ").split())


def find_player(ratings: pd.DataFrame, query: str) -> int:
    """Player id for a name (or an id). Accents, case and dots do not matter;
    ``name@2017-18`` looks only at players who appeared that season."""
    name, _, season = query.partition("@")
    pool = ratings
    if season:
        pool = ratings[ratings["season"] == parse_seasons(season)[0]]
    if name.strip().isdigit() and int(name) in set(pool["player_id"]):
        return int(name)
    people = (pool.groupby(["player_id", "player"])
              .agg(n=("off_poss", "sum"), a=("season", "min"), b=("season", "max"))
              .reset_index().sort_values("n", ascending=False))
    q = _plain(name)
    plain = people["player"].map(_plain)
    hits = people[plain == q]
    if hits.empty:
        hits = people[plain.map(lambda n: all(w in n for w in q.split()))]
    if hits.empty:
        raise SystemExit(f"No player matches {query!r}")
    if len(hits) > 1:
        lines = "\n".join(f"  {r.player_id:>8}  {r.player}  {r.a} to {r.b}"
                          for r in hits.head(8).itertuples())
        raise SystemExit(f"{query!r} matches several players. Use more of the name, "
                         f"name@season, or the number:\n{lines}")
    return int(hits.iloc[0]["player_id"])


def _show(df: pd.DataFrame) -> None:
    print(df.to_string(index=False, float_format=lambda v: f"{v:.1f}"))


def cmd_download(a) -> int:
    from .sources import download
    download(a.data_dir, parse_seasons(a.seasons), refresh=a.refresh)
    return 0


def cmd_build(a) -> int:
    from .build import build, is_current
    from .sources import download, raw_files

    seasons = parse_seasons(a.seasons)
    need = [s for s in seasons if a.force or not is_current(a.data_dir, s)]
    if need:
        download(a.data_dir, need)      # skips whatever is already on disk
    empty = [s for s in seasons if season_end_year(s) > LAST_MIRROR_END
             and not raw_files(a.data_dir, s)]
    if empty:
        print(f"No games published yet for {', '.join(empty)}")
        seasons = [s for s in seasons if s not in empty]
    t = time.time()
    rows = build(a.data_dir, seasons, workers=a.workers, force=a.force)
    if not rows:
        print("Everything requested is already built.")
        return 0
    print(f"{sum(r['games'] for r in rows):,} games, {sum(r['poss'] for r in rows):,} possessions "
          f"in {time.time() - t:.0f}s; {sum(r['failed'] for r in rows)} games failed")
    return 0


def cmd_validate(a) -> int:
    from .validate import validate
    table, problems = validate(a.data_dir, _built(a))
    _show(table.rename(columns=lambda c: c.replace("_", " ")))
    print("\nAll checks passed." if not problems else "\nPROBLEMS\n" + "\n".join(problems))
    return 1 if problems else 0


def _built(a) -> list[str]:
    from .ratings import built_seasons
    have = built_seasons(a.data_dir)
    if a.seasons == "all":
        out = have
    else:
        out = [s for s in parse_seasons(a.seasons) if s in have]
    if not out:
        raise SystemExit("None of those seasons are built yet. Run `fablerapm build` first.")
    return out


def cmd_fit(a) -> int:
    from .ratings import VERSIONS, fit_ratings, results_dir
    seasons = _built(a)
    if a.no_box:
        jobs = [(VERSIONS["box"], False)]
    else:
        names = [a.version] if a.version in VERSIONS else list(VERSIONS)
        jobs = [(VERSIONS[n], True) for n in names
                if any(season_end_year(s) >= VERSIONS[n].first for s in seasons)]
    for version, box in jobs:
        t = time.time()
        ratings, meta = fit_ratings(a.data_dir, version, seasons, relearn=a.relearn, box=box)
        print(f"{version.label if box else 'Lineup results only'}: "
              f"{meta['possessions']:,} possessions, {len(ratings):,} player-seasons "
              f"in {time.time() - t:.0f}s -> {results_dir(a.data_dir)}")
    last = ratings["season"].max()
    print(f"\nTop 10, {last}")
    _show(_leaders(ratings[ratings["season"] == last], 10))
    return 0


def _leaders(r: pd.DataFrame, n: int, min_poss: float | None = None, by: str = "rapm",
             games: str = "regular", weight: float = 0.5, sure: float | None = None,
             ) -> pd.DataFrame:
    from .ratings import mixed, season_wins
    total, each = (season_wins(r, games, x)["rapm"] for x in (False, True))
    playoff_poss = (r["playoff_off_poss"] + r["playoff_def_poss"]) / 2
    poss = (r["off_poss"] + r["def_poss"]) / 2
    if games == "playoffs":         # only people who were actually there
        # lower early on, when nobody has played much yet
        floor = np.minimum(250, 0.35 * playoff_poss.groupby(r["season"]).transform("max"))
        keep = (playoff_poss >= (min_poss if min_poss is not None else floor)) & (playoff_poss > 0)
    else:
        most = poss.groupby(r["season"]).transform("max")      # seasons differ in length
        keep = poss >= (min_poss if min_poss is not None else 0.35 * most)
    r = mixed(r, {"regular": 0.0, "both": weight, "playoffs": 1.0}[games], sure)
    r = r.assign(poss=(poss - playoff_poss).astype(int), po=playoff_poss.astype(int))[keep]
    order = {"wins": total, "per-game": each}.get(by)
    if order is not None:
        r = r.loc[order[r.index].sort_values(ascending=False).index].head(n)
    else:
        r = r.sort_values(f"{by}_floor" if sure else by, ascending=False).head(n)
    out = r[["player", "team", "season", "orapm", "drapm", "rapm", "rapm_sd"]].copy()
    out.insert(0, "#", range(1, len(out) + 1))
    if sure:
        out[f"{by}_floor"] = r[f"{by}_floor"]
    out["wins"], out["per game"] = total[r.index], each[r.index].map("{:.2f}".format)
    out["poss"], out["playoff poss"] = r["poss"], r["po"]
    if games == "playoffs":
        out["regular"] = r["rapm"] - r["playoff_record"] - r["playoff_lift"]
        out["usual gain"] = r["playoff_lift"].map("{:+.1f}".format)
        out["own record"] = r["playoff_record"].map("{:+.1f}".format)
        out["team result"] = [f"{x:+.1f} +/- {e:.1f}" for x, e in
                                 zip(r["playoff_result"], r["playoff_result_se"])]
    return out.rename(columns={"orapm": "off", "drapm": "def", "rapm": "total",
                               "rapm_sd": "+/-", f"{by}_floor": f"{100 - 100 * (sure or 0):g}% lower bound"})


def cmd_top(a) -> int:
    from .ratings import load_ratings
    r = load_ratings(a.data_dir, a.version)
    if a.season == "ever":
        by = r.copy()
    else:
        season = r["season"].max() if a.season == "latest" else parse_seasons(a.season)[0]
        by = r[r["season"] == season]
        if by.empty:
            raise SystemExit(f"No ratings for {season}")
    col = {"total": "rapm", "off": "orapm", "def": "drapm"}.get(a.by, a.by)
    if col == a.by and a.lower_bound:
        raise SystemExit("--lower-bound goes with --by total, off or def")
    if a.games == "playoffs" and not (by["playoff_off_poss"] > 0).any():
        raise SystemExit("No playoffs have been played that season yet")
    _show(_leaders(by, a.n, a.min_poss, col, a.games, a.playoff_weight / 100,
                   1 - a.lower_bound / 100 if a.lower_bound else None))
    print("\nwins: added over the ninth or tenth man of an average team. Per game leaves out\n"
          "games he left early, usually hurt.")
    if a.games == "playoffs":
        print("\ntotal = regular season level + the usual playoff gain for someone that good + his own\n"
              "playoff record, this year's and others'.\n"
              "team result: how much better or worse than expected his team did with him on\n"
              "the floor, per 100 possessions. Mostly luck.")
    return 0


def cmd_careers(a) -> int:
    from .careers import MIN_CAREER, SPANS, wins
    from .ratings import load_careers, mixed
    c = load_careers(a.data_dir, a.version)
    least = MIN_CAREER if a.min_poss is None else a.min_poss
    weight = {"regular": 0.0, "both": a.playoff_weight / 100, "playoffs": 1.0}[a.games]
    sure = 1 - a.lower_bound / 100 if a.lower_bound else None
    every, peak, row, some = (c[c["span"] == k].set_index("player_id") for k in SPANS)
    poss = every["playoff_poss"] if a.games == "playoffs" else every["poss"] + every["playoff_poss"]
    if a.games == "playoffs":
        least = 1000 if a.min_poss is None else a.min_poss
    views = {"average": mixed(every, weight, sure), "peak": mixed(peak, weight, sure),
             "row": mixed(row, weight, sure), "any": mixed(some, weight, sure),
             "wins": mixed(wins(every, a.games), 0.0, sure)}
    col = "rapm_floor" if sure else "rapm"
    top = views[a.rank].loc[lambda x: poss.reindex(x.index) >= least]
    ids = top.sort_values(col, ascending=False).head(a.n).index
    avg, top1, best, some, won = (views[k].loc[ids] for k in ("average", "peak", "row", "any", "wins"))
    pm = lambda x, d: [f"{v:.{d}f} +/- {s:.{d}f}" for v, s in zip(x["rapm"], x["rapm_sd"])]
    out = pd.DataFrame({
        "#": range(1, len(ids) + 1), "player": avg["player"],
        "years": [f"{'...' if cut else ''}{x[:4]}-{y[-2:]}" for cut, x, y in
                  zip(avg["cut_short"], avg["from"], avg["to"])],
        "off": avg["orapm"], "def": avg["drapm"], "average": pm(avg, 1),
        "peak": pm(top1, 1), "season": top1["from"],
        "best 5 in a row": pm(best, 1), "when": [f"{x[:4]}-{y[-2:]}" for x, y in
                                               zip(best["from"], best["to"])],
        "best 5, any years": pm(some, 1),
        "wins": pm(won, 0),
        "per game": wins(every.loc[ids], a.games, per_game=True)["rapm"].map("{:.2f}".format),
        "poss": avg["poss"].astype(int),
        "playoff poss": avg["playoff_poss"].astype(int)})
    if sure:
        out.insert(3, f"{a.lower_bound:g}% lower bound", views[a.rank].loc[ids, col])
    _show(out)
    print("\naverage, peak, best 5: points per 100 possessions better than an average player.\n"
          "wins: added over the ninth or tenth man of an average team, "
          + {"regular": "regular season.", "playoffs": "playoffs.",
             "both": "regular season plus playoffs."}[a.games]
          + "\n...: his career began before these data do.")
    return 0


def cmd_player(a) -> int:
    from .ratings import load_ratings
    r = load_ratings(a.data_dir, a.version)
    x = r[r["player_id"] == find_player(r, " ".join(a.name))].sort_values("season")
    print(x["player"].iloc[0])
    out = x[["season", "team", "games", "orapm", "drapm", "rapm", "rapm_sd", "playoff_rapm",
             "plain_rapm"]]
    _show(out.rename(columns={"orapm": "off", "drapm": "def", "rapm": "total",
                              "rapm_sd": "+/-", "playoff_rapm": "in playoffs",
                              "plain_rapm": "plain RAPM"}))
    return 0


def cmd_matchup(a) -> int:
    from .ratings import load_ratings
    r = load_ratings(a.data_dir, a.version)
    net, var = np.zeros(2), np.zeros(2)
    for i, side in enumerate((a.lineup, a.versus)):
        if not side:
            print("\nvs. a league-average lineup")
            continue
        names = [n.strip() for n in side.split(",")]
        if len(names) != 5:
            raise SystemExit("A lineup needs exactly five comma-separated players")
        rows = []
        for n in names:
            pid = find_player(r, n)
            n, _, season = n.partition("@")
            x = r[r["player_id"] == pid].sort_values("season")
            if season:
                x = x[x["season"] == parse_seasons(season)[0]]
                if x.empty:
                    raise SystemExit(f"{n} has no {season} season")
            rows.append(x.iloc[-1])
        t = pd.DataFrame(rows)[["player", "season", "orapm", "drapm", "rapm"]]
        print("\n" + t.rename(columns={"orapm": "off", "drapm": "def", "rapm": "total"})
              .to_string(index=False, float_format=lambda v: f"{v:.1f}"))
        net[i] = t["rapm"].sum()
        var[i] = sum(x["rapm_sd"] ** 2 for x in rows)
    print(f"\nExpected margin: {net[0] - net[1]:+.1f} per 100 possessions "
          f"(+/- {np.sqrt(var.sum()):.1f}), roughly one game")
    return 0


def cmd_evaluate(a) -> int:
    from .evaluate import run_evaluation
    run_evaluation(a.data_dir, _built(a), a.version, quick=a.quick)
    return 0


def cmd_explorer(a) -> int:
    from .explorer import write_explorer
    print(f"wrote {write_explorer(a.data_dir, a.out)}")
    return 0


def cmd_update(a) -> int:
    from .build import build, season_dir
    from .ratings import built_seasons, results_dir
    from .sources import download, raw_files
    season = season_str(current_season_end_year())
    download(a.data_dir, [season], refresh=True)
    if not raw_files(a.data_dir, season):
        print(f"No games published yet for {season}")
        return 0
    # Decide from what is on disk, not from this download, so that a run
    # interrupted halfway is finished by the next one.
    build(a.data_dir, [season])
    ratings = results_dir(a.data_dir) / "ratings_tracking.csv"
    newest = max((season_dir(a.data_dir, s) / "games.parquet").stat().st_mtime
                 for s in built_seasons(a.data_dir))
    if ratings.exists() and ratings.stat().st_mtime > newest:
        print("Ratings are up to date.")
        return 0
    a.relearn = a.no_box = False
    a.seasons, a.version = "all", None
    return cmd_fit(a)


def cmd_all(a) -> int:
    a.refresh = a.force = a.relearn = a.no_box = False
    a.workers = a.out = a.version = None
    for step in (cmd_download, cmd_build, cmd_validate, cmd_fit, cmd_explorer):
        code = step(a)
        if code:
            return code
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="fablerapm", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=None,
                        help="default: ./data, or $FABLERAPM_DATA_DIR")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def add(name, fn, seasons=False):
        p = sub.add_parser(name)
        p.set_defaults(func=fn)
        if seasons:
            p.add_argument("--seasons", default="all",
                           help="all, 2023-24, 2015-16:2023-24, recent-5, or a mix")
        return p

    add("download", cmd_download, True).add_argument("--refresh", action="store_true")
    p = add("build", cmd_build, True)
    p.add_argument("--force", action="store_true", help="re-parse seasons already built")
    p.add_argument("--workers", type=int, default=None)
    add("validate", cmd_validate, True)
    which = "tracking (2016-17 on, default) or box (1996-97 on, box scores only)"
    p = add("fit", cmd_fit, True)
    p.add_argument("--version", choices=["tracking", "box"], default=None, help="default: both")
    p.add_argument("--relearn", action="store_true",
                   help="re-estimate the prior's strengths (several minutes)")
    p.add_argument("--no-box", action="store_true",
                   help="lineup results only, ignoring box scores")
    top = add("top", cmd_top)
    top.add_argument("season", nargs="?", default="latest", help="2015-16, latest, or ever")
    top.add_argument("-n", type=int, default=20)
    top.add_argument("--by", choices=["total", "off", "def", "wins", "per-game"], default="total")
    top.add_argument("--games", choices=["regular", "both", "playoffs"], default="regular",
                     help="what to rate him on; playoffs lists only those who played in them")
    top.add_argument("--playoff-weight", type=float, default=50, metavar="PERCENT",
                     help="how much the playoffs count with --games both (default 50)")
    top.add_argument("--lower-bound", type=float, default=None, metavar="PERCENT",
                     help="rank by this lower bound, e.g. 10: a 10%% chance he is worse")
    top.add_argument("--min-poss", type=float, default=None)
    player = add("player", cmd_player)
    player.add_argument("name", nargs="+")
    match = add("matchup", cmd_matchup)
    match.add_argument("lineup", help='"A, B, C, D, E"; add @2015-16 to pick a season')
    match.add_argument("versus", nargs="?")
    careers = add("careers", cmd_careers)
    careers.add_argument("-n", type=int, default=20)
    careers.add_argument("--rank", choices=["average", "peak", "row", "any", "wins"], default="wins")
    careers.add_argument("--games", choices=["regular", "both", "playoffs"], default="both")
    careers.add_argument("--playoff-weight", type=float, default=50, metavar="PERCENT",
                         help="how much the playoffs count in averages with --games both")
    careers.add_argument("--lower-bound", type=float, default=None, metavar="PERCENT")
    careers.add_argument("--min-poss", type=float, default=None)
    for p in (top, careers, player, match):
        p.add_argument("--version", choices=["tracking", "box", "nobox"], default="tracking",
                       help=which + "; nobox is written by `fit --no-box`")
    p = add("evaluate", cmd_evaluate, True)
    p.add_argument("--version", choices=["tracking", "box"], default="box", help=which)
    p.add_argument("--quick", action="store_true", help="hold-out test only, two folds")
    add("explorer", cmd_explorer).add_argument("--out", type=Path, default=None)
    add("update", cmd_update)
    add("all", cmd_all, True)

    a = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):   # Windows pipes default to cp1252
        sys.stdout.reconfigure(errors="replace" if sys.stdout.isatty() else None,
                               encoding=None if sys.stdout.isatty() else "utf-8")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    a.data_dir = a.data_dir or default_data_dir()
    try:
        return a.func(a)
    except BrokenPipeError:     # e.g. piped into `head`
        sys.stderr.close()
        return 0
    except (OSError, ValueError, RuntimeError) as exc:   # requests errors are OSErrors
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
