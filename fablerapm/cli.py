"""Command line.

    fablerapm download   fetch raw play-by-play (about 350 MB for all 30 seasons)
    fablerapm build      parse it into possessions
    fablerapm validate   check the parse against official NBA box scores
    fablerapm fit        fit the model, write data/results/ratings.csv
    fablerapm top        best players of a season
    fablerapm player     one player's career
    fablerapm matchup    what two lineups should do to each other
    fablerapm evaluate   compare rating methods on games they never saw
    fablerapm explorer   write the interactive web page
    fablerapm update     add this season's games so far (needs cdn.nba.com)
    fablerapm all        download + build + validate + fit + explorer
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from .config import current_season_end_year, default_data_dir, parse_seasons, season_str

logger = logging.getLogger("fablerapm")


def _plain(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).lower().strip()


def find_player(ratings: pd.DataFrame, query: str) -> int:
    """Player id for a name; accents and case do not matter."""
    people = (ratings.groupby(["player_id", "player"])["off_poss"].sum()
              .reset_index().sort_values("off_poss", ascending=False))
    q = _plain(query)
    plain = people["player"].map(_plain)
    hits = people[plain == q]
    if hits.empty:
        hits = people[plain.map(lambda n: all(w in n for w in q.split()))]
    if hits.empty:
        raise SystemExit(f"No player matches {query!r}")
    if len(hits) > 1 and _plain(hits.iloc[0]["player"]) != q:
        names = ", ".join(hits["player"].head(8))
        raise SystemExit(f"{query!r} matches several players: {names}")
    return int(hits.iloc[0]["player_id"])


def _show(df: pd.DataFrame) -> None:
    print(df.to_string(index=False, float_format=lambda v: f"{v:.1f}"))


def cmd_download(a) -> int:
    from .sources import download
    download(a.data_dir, parse_seasons(a.seasons), refresh=a.refresh)
    return 0


def cmd_build(a) -> int:
    from .build import build, is_built
    from .sources import download, mirror_names, raw_dir

    seasons = parse_seasons(a.seasons)
    need = [s for s in seasons if a.force or not is_built(a.data_dir, s)]
    lacking = [s for s in need if not any(
        (raw_dir(a.data_dir) / f"{n}.tar.xz").exists() for _, n in mirror_names(s))]
    if lacking:
        download(a.data_dir, lacking)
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
    from .ratings import fit_ratings, results_dir
    t = time.time()
    ratings, meta = fit_ratings(a.data_dir, _built(a), relearn=a.relearn, box=not a.no_box)
    print(f"{meta['possessions']:,} possessions, {len(ratings):,} player-seasons "
          f"in {time.time() - t:.0f}s -> {results_dir(a.data_dir)}")
    last = ratings["season"].max()
    print(f"\nTop 10, {last}")
    _show(_leaders(ratings[ratings["season"] == last], 10))
    return 0


def _leaders(r: pd.DataFrame, n: int, min_poss: float | None = None,
             by: str = "rapm") -> pd.DataFrame:
    poss = (r["off_poss"] + r["def_poss"]) / 2
    floor = min_poss if min_poss is not None else 0.35 * poss.max()
    r = r[poss >= floor].sort_values(by, ascending=False).head(n)
    out = r[["player", "team", "season", "orapm", "drapm", "rapm", "rapm_sd"]].copy()
    out.insert(0, "#", range(1, len(out) + 1))
    out["best in league"] = (100 * r["p_best"]).round().astype(int).astype(str) + "%"
    return out.rename(columns={"orapm": "off", "drapm": "def", "rapm": "total",
                               "rapm_sd": "+/-"})


def cmd_top(a) -> int:
    from .ratings import load_ratings
    r = load_ratings(a.data_dir)
    if a.season == "ever":
        by = r.copy()
    else:
        season = r["season"].max() if a.season == "latest" else parse_seasons(a.season)[0]
        by = r[r["season"] == season]
        if by.empty:
            raise SystemExit(f"No ratings for {season}")
    col = {"total": "rapm", "off": "orapm", "def": "drapm"}[a.by]
    _show(_leaders(by, a.n, a.min_poss, col))
    return 0


def cmd_player(a) -> int:
    from .ratings import load_ratings
    r = load_ratings(a.data_dir)
    x = r[r["player_id"] == find_player(r, " ".join(a.name))]
    print(x["player"].iloc[0])
    out = x[["season", "team", "games", "orapm", "drapm", "rapm", "rapm_sd", "plain_rapm"]]
    _show(out.rename(columns={"orapm": "off", "drapm": "def", "rapm": "total",
                              "rapm_sd": "+/-", "plain_rapm": "plain RAPM"}))
    return 0


def cmd_matchup(a) -> int:
    from .ratings import load_ratings
    r = load_ratings(a.data_dir)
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
            n, _, season = n.partition("@")
            pid = find_player(r, n)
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
          f"(+/- {np.sqrt(var.sum()):.1f}), about {(net[0] - net[1]):+.0f} over a full game")
    return 0


def cmd_evaluate(a) -> int:
    from .evaluate import run_evaluation
    run_evaluation(a.data_dir, _built(a), quick=a.quick)
    return 0


def cmd_explorer(a) -> int:
    from .explorer import write_explorer
    print(f"wrote {write_explorer(a.data_dir, a.out)}")
    return 0


def cmd_update(a) -> int:
    from .build import build
    from .sources import download, fetch_live
    season = season_str(current_season_end_year())
    download(a.data_dir, [season])   # rosters, for birth dates
    n = fetch_live(a.data_dir, season)
    print(f"{n} new games")
    if n:
        build(a.data_dir, [season], force=True)
        a.relearn = a.no_box = False
        a.seasons = "all"
        return cmd_fit(a)
    return 0


def cmd_all(a) -> int:
    a.refresh = a.force = a.relearn = a.no_box = False
    a.workers = a.out = None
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
    p = add("fit", cmd_fit, True)
    p.add_argument("--relearn", action="store_true",
                   help="re-estimate the prior's strengths (several minutes)")
    p.add_argument("--no-box", action="store_true",
                   help="lineup results only, ignoring box scores")
    p = add("top", cmd_top)
    p.add_argument("season", nargs="?", default="latest", help="2015-16, latest, or ever")
    p.add_argument("-n", type=int, default=20)
    p.add_argument("--by", choices=["total", "off", "def"], default="total")
    p.add_argument("--min-poss", type=float, default=None)
    add("player", cmd_player).add_argument("name", nargs="+")
    p = add("matchup", cmd_matchup)
    p.add_argument("lineup", help='"A, B, C, D, E"; add @2015-16 to pick a season')
    p.add_argument("versus", nargs="?")
    add("evaluate", cmd_evaluate, True).add_argument(
        "--quick", action="store_true", help="hold-out test only, two folds")
    add("explorer", cmd_explorer).add_argument("--out", type=Path, default=None)
    add("update", cmd_update)
    add("all", cmd_all, True)

    a = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    a.data_dir = a.data_dir or default_data_dir()
    try:
        return a.func(a)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
