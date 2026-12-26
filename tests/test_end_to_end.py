"""A made-up league, written as raw play-by-play, through the real CLI."""

import io
import json
import tarfile

import numpy as np
import pandas as pd
import pytest

from fablerapm import cli, sources, validate
from fablerapm.build import load
from fablerapm.config import parse_seasons, season_end_year
from fablerapm.events import CDN_COLUMNS

TEAMS = [1610612737, 1610612738, 1610612739, 1610612740]
SEASONS = ["2022-23", "2023-24"]        # both versions of the ratings cover these


def skills(rng):
    """player id -> (offence, defence) in points per possession."""
    return {t * 0 + 1000 * (i + 1) + j: rng.normal(0, 0.09, 2)
            for i, t in enumerate(TEAMS) for j in range(9)}


def play_game(rng, gid, home, away, skill):
    ids = {t: [1000 * (TEAMS.index(t) + 1) + j for j in range(9)] for t in (home, away)}
    rows, order = [], [0]
    score = {home: 0, away: 0}

    def add(period, sec, typ, sub="", pid=0, team=0, result="", descr="", name=""):
        order[0] += 10
        rows.append([int(gid), order[0], f"PT{int(sec // 60):02d}M{sec % 60:05.2f}S", period, typ,
                     sub, descr, pid, team, score[home], score[away], result, 10, 0, 0, 0, 0,
                     name or f"P. {pid}", ""])

    floor = {t: list(rng.choice(ids[t], 5, replace=False)) for t in (home, away)}
    off = home
    for period in range(1, 5):
        add(period, 720, "period", "start")
        sec = 720.0
        while sec > 16:
            sec -= rng.uniform(10, 15)
            foe = away if off == home else home
            p = 0.52 + (sum(skill[q][0] for q in floor[off])
                        - sum(skill[q][1] for q in floor[foe])) / 2
            shooter = int(rng.choice(floor[off]))
            if rng.random() < p:
                score[off] += 2
                add(period, sec, "2pt", "Layup", shooter, off, "Made")
            else:
                add(period, sec, "2pt", "Jump Shot", shooter, off, "Missed")
                sec -= 1
                add(period, sec, "rebound", "defensive", int(rng.choice(floor[foe])), foe)
            if rng.random() < 0.25:
                for t in (home, away):
                    out = floor[t][rng.integers(5)]
                    new = int(rng.choice([q for q in ids[t] if q not in floor[t]]))
                    add(period, sec, "substitution", "out", int(out), t)
                    add(period, sec, "substitution", "in", new, t)
                    floor[t][floor[t].index(out)] = new
            off = foe
        add(period, 0, "period", "end")
    return rows, score


@pytest.fixture(scope="module")
def league(tmp_path_factory):
    rng = np.random.default_rng(0)
    root = tmp_path_factory.mktemp("league")
    raw = root / "raw"
    raw.mkdir()
    skill, finals = skills(rng), {}
    for season in SEASONS:
        rows = []
        year = season_end_year(season) - 1
        for n in range(90):
            home, away = rng.choice(TEAMS, 2, replace=False)
            gid = f"002{year % 100}{n + 1:05d}"
            r, finals[gid] = play_game(rng, gid, int(home), int(away), skill)
            rows += r
        text = pd.DataFrame(rows, columns=CDN_COLUMNS).to_csv(index=False).encode()
        with tarfile.open(raw / f"cdnnba_{year}.tar.xz", "w:xz") as tar:
            info = tarfile.TarInfo(f"cdnnba_{year}.csv")
            info.size = len(text)
            tar.addfile(info, io.BytesIO(text))
    pd.DataFrame({"player_id": list(skill), "name": [f"Player {p}" for p in skill]}).to_csv(
        raw / "players.csv", index=False)
    return root, skill, finals


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    # a build looks for files it lacks; here every source says "no such file"
    monkeypatch.setattr(sources, "_get", lambda *a, **k: None)

    def no_network(*a, **k):
        raise AssertionError("tests must not touch the network")
    monkeypatch.setattr(sources.requests, "get", no_network)
    monkeypatch.setattr(validate, "official_box", lambda *a: None)


def run(root, *args):
    return cli.main(["--data-dir", str(root), *args])


def test_whole_pipeline(league, capsys):
    root, skill, finals = league
    spec = f"{SEASONS[0]}:{SEASONS[1]}"
    assert run(root, "build", "--seasons", spec, "--workers", "2") == 0
    games = load(root, SEASONS, "games").set_index("game_id")
    assert len(games) == len(finals)
    for gid, score in finals.items():
        g = games.loc[gid]
        assert {g.home: g.home_pts, g.away: g.away_pts} == score
    assert run(root, "validate") == 0
    assert run(root, "build", "--seasons", spec) == 0          # nothing left to do

    assert run(root, "fit") == 0
    r = pd.read_csv(root / "results" / "ratings_box.csv")
    assert (root / "results" / "ratings_tracking.csv").exists()
    assert set(r["season"]) == set(SEASONS)
    box = load(root, SEASONS, "box")
    played = box[box["off_poss"] + box["def_poss"] > 0].groupby(["season", "player_id"]).size()
    assert (r.set_index(["season", "player_id"])["games"] == played).all()
    truth = r["player_id"].map(lambda p: skill[p].sum())
    assert np.corrcoef(truth, r["rapm"])[0, 1] > 0.75
    np.testing.assert_allclose(r["orapm"] + r["drapm"], r["rapm"], atol=0.0021)
    for _, s in r.groupby("season"):                           # centred on the average player
        assert abs(np.average(s["orapm"], weights=s["off_poss"])) < 0.01
    assert r["rapm_sd"].between(0.1, 10).all()
    meta = json.loads((root / "results" / "model_box.json").read_text())
    assert meta["games"] == len(finals)

    capsys.readouterr()
    best = r[r["season"] == SEASONS[1]].sort_values("rapm").iloc[-1]
    assert run(root, "top", "-n", "3", "--min-poss", "0", "--version", "box") == 0
    assert best["player"] in capsys.readouterr().out
    assert run(root, "top", "-n", "3", "--games", "both", "--lower-bound", "10") == 0
    assert "10% lower bound" in capsys.readouterr().out
    for rank in ("average", "peak", "row", "any", "wins"):
        assert run(root, "careers", "-n", "3", "--rank", rank, "--min-poss", "0",
                   "--lower-bound", "10") == 0
        assert "best 5, any years" in capsys.readouterr().out
    for by in ("wins", "per-game"):
        assert run(root, "top", "-n", "3", "--by", by) == 0
        assert "per game" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="No playoffs"):
        run(root, "top", "--games", "playoffs")
    assert run(root, "player", *best["player"].split()) == 0
    five = ", ".join(f"Player {1000 + j}" for j in range(5))
    assert run(root, "matchup", five, five) == 0
    assert "Expected margin: +0.0" in capsys.readouterr().out


def _current_season_file(rng, skill, n):
    """A SportsDataverse-style file for a season in progress (v3, snake_case)."""
    kind = {"2pt": None, "rebound": "Rebound", "period": "period"}
    out = []
    for g in range(1, n + 1):
        rows, _ = play_game(rng, f"00224{g:05d}", TEAMS[0], TEAMS[1], skill)
        df = pd.DataFrame(rows, columns=CDN_COLUMNS)
        subs = df[df["actionType"] == "substitution"].reset_index(drop=True)
        entering = dict(zip(subs["orderNumber"][::2], subs["personId"][1::2]))
        for r in df.itertuples():
            if r.actionType == "substitution" and r.subType == "in":
                continue
            typ = ("Substitution" if r.actionType == "substitution"
                   else kind[r.actionType] or f"{r.shotResult} Shot")
            text = (f"SUB: P{entering[r.orderNumber]} FOR P{r.personId}"
                    if typ == "Substitution" else "")
            home = r.teamId == TEAMS[0]
            out.append({
                "game_id": f"00224{g:05d}", "action_id": r.orderNumber,
                "action_number": r.orderNumber, "clock": r.clock, "period": r.period,
                "action_type": typ, "sub_type": r.subType, "person_id": r.personId,
                "team_id": r.teamId, "location": "h" if home else "v" if r.teamId else "",
                "score_home": str(r.scoreHome), "score_away": str(r.scoreAway),
                "shot_result": r.shotResult, "shot_value": 2 if "pt" in r.actionType else 0,
                "shot_distance": 1, "player_name": f"P{r.personId}",
                "player_name_i": f"P{r.personId}", "description": text})
    return pd.DataFrame(out)


def test_update_adds_the_season_in_progress(league, tmp_path, monkeypatch, capsys):
    import shutil
    from fablerapm import build, config
    root = tmp_path / "copy"
    shutil.copytree(league[0], root)
    assert run(root, "build", "--seasons", ":".join(SEASONS)) == 0
    df = _current_season_file(np.random.default_rng(9), league[1], 9)
    # the ninth game is still being played: no end of its last period yet
    late = (df["game_id"] == "0022400009") & (df["period"] == 4)
    df = df[~(late & (df["action_type"] == "period") & (df["sub_type"] == "end"))]
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)

    class Reply:
        content = buf.getvalue()

    monkeypatch.setattr(sources, "_get", lambda url, tries=4: Reply
                        if url.endswith("nba_play_by_play_2025.parquet") else None)
    for module in (sources, cli, config):
        monkeypatch.setattr(module, "LAST_MIRROR_END", 2024)
    monkeypatch.setattr(cli, "current_season_end_year", lambda: 2025)
    real = build.build
    monkeypatch.setattr(build, "build", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("cut")))
    assert run(root, "update") == 1                 # downloaded, then died
    monkeypatch.setattr(build, "build", lambda d, s, **k: real(d, s, workers=1))
    assert run(root, "update") == 0                 # finishes what the first one started
    games = load(root, ["2024-25"], "games")
    assert len(games) == 8 and (games["score_diff"] == 0).all()
    assert games["ghost_events"].sum() == 0
    r = pd.read_csv(root / "results" / "ratings_tracking.csv")
    assert "2024-25" in set(r["season"])
    capsys.readouterr()
    assert run(root, "update") == 0
    assert "up to date" in capsys.readouterr().out


def test_partial_download_is_rebuilt_when_the_rest_arrives(league, tmp_path):
    import shutil
    from fablerapm.build import is_current
    root = tmp_path / "copy"
    shutil.copytree(league[0], root)
    assert run(root, "build", "--seasons", SEASONS[0]) == 0
    assert is_current(root, SEASONS[0])
    shutil.copy(root / "raw" / "cdnnba_2023.tar.xz", root / "raw" / "cdnnba_po_2022.tar.xz")
    assert not is_current(root, SEASONS[0])


def test_namesakes_have_to_be_told_apart():
    r = pd.DataFrame({"player_id": [1, 2, 3], "player": ["Mike James", "Mike James", "P.J. Tucker"],
                      "season": ["2005-06", "2017-18", "2017-18"], "off_poss": [9, 1, 5]})
    with pytest.raises(SystemExit, match="several"):
        cli.find_player(r, "Mike James")
    assert cli.find_player(r, "mike james@2017-18") == 2
    assert cli.find_player(r, "1") == 1
    assert cli.find_player(r, "pj tucker") == 3


def test_missing_data_is_explained(tmp_path, capsys):
    with pytest.raises(SystemExit, match="fablerapm build"):
        run(tmp_path, "fit")
    assert run(tmp_path, "top") == 1
    assert "fablerapm fit" in capsys.readouterr().err


def test_all_time_list_judges_playing_time_within_each_season():
    base = {f"{pre}{m}{suf}": 1.0 for pre in ("", "playoff_") for m in ("orapm", "drapm", "rapm")
            for suf in ("", "_sd")}
    base |= {f"playoff_{m}_cov": 1.0 for m in ("orapm", "drapm", "rapm")}
    base |= {"playoff_off_poss": 0, "playoff_def_poss": 0, "team": "X", "playoff_record": 0.0, "playoff_lift": 0.0,
             "playoff_result": 0.0, "playoff_result_se": 1.0, "full_poss": 100.0, "full_games": 2,
             "full_playoff_poss": 0.0, "full_playoff_games": 0}
    rows = [("long", "2018-19", 8000), ("bench", "2018-19", 1000), ("short", "2019-20", 1500)]
    r = pd.DataFrame([{**base, "player": n, "season": s, "off_poss": p, "def_poss": p}
                      for n, s, p in rows])
    assert set(cli._leaders(r, 10)["player"]) == {"long", "short"}
    r.loc[2, ["playoff_off_poss", "playoff_def_poss"]] = 60     # first games of a playoffs
    assert list(cli._leaders(r, 10, games="playoffs")["player"]) == ["short"]


def test_season_specs():
    assert parse_seasons("2019-20") == ["2019-20"]
    assert parse_seasons("1998-99:2000-01") == ["1998-99", "1999-00", "2000-01"]
    assert parse_seasons("2020, 2018-19") == ["2018-19", "2019-20"]
    assert len(parse_seasons("all")) >= 30
    for bad in ("2019-21", "1995-96", "2020:2019", "", "banana"):
        with pytest.raises(ValueError):
            parse_seasons(bad)
