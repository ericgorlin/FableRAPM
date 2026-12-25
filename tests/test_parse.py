"""Possession rules, one hand-written play sequence at a time."""

import gzip
from pathlib import Path

import pandas as pd
import pytest

from fablerapm.events import (
    END, FOUL, FT, JUMP, NORMAL, REB, RETAIN, SHOT, START, SUB, TECH, TOV,
    CDN_COLUMNS, V2_COLUMNS, V3_COLUMNS, Event, GameEvents, parse_cdn, parse_v2, parse_v3,
    v3_roster,
)
from fablerapm.parse import POSS_COLUMNS, parse_game

A, B = 1610612737, 1610612738      # home, away
AS, BS = [1, 2, 3, 4, 5], [11, 12, 13, 14, 15]
FIX = Path(__file__).parent / "fixtures"


def game(*events, minutes=True):
    """Wrap events in one period in which all ten starters are identifiable."""
    evs = [Event(1, 720.0, START)]
    evs += [Event(1, 719.0, FOUL, A, p) for p in AS]
    evs += [Event(1, 719.0, FOUL, B, p) for p in BS]
    evs += list(events) + [Event(1, 0.0, END)]
    team = {**dict.fromkeys(AS + [6, 7], A), **dict.fromkeys(BS + [16, 17], B)}
    p = parse_game(GameEvents("0020000001", evs, A, B, team, {}, None))
    return pd.DataFrame(p.poss, columns=POSS_COLUMNS), p


def shot(sec, team, p, made, value=2, ast=0):
    return Event(1, sec, SHOT, team, p, ast, value=value, made=made)


def ft(sec, team, p, made, n=1, of=1, fl=NORMAL):
    return Event(1, sec, FT, team, p, value=1, made=made, ft_n=n, ft_of=of, flavour=fl)


def seq(df):
    """(offence, points) of each possession, ignoring the final empty one."""
    return [("A" if t == A else "B", int(p)) for t, p in zip(df.off_team, df.pts)]


def test_make_miss_turnover_alternate():
    df, _ = game(shot(700, A, 1, True), shot(680, B, 11, False), Event(1, 678, REB, A, 2),
                 Event(1, 660, TOV, A, 1, 12), shot(640, B, 11, True, 3))
    assert seq(df) == [("A", 2), ("B", 0), ("A", 0), ("B", 3), ("A", 0)]


def test_offensive_rebound_extends_possession():
    df, _ = game(shot(700, A, 1, False), Event(1, 698, REB, A, 2), shot(696, A, 2, True))
    assert seq(df)[0] == ("A", 2)
    assert df.oreb[0] == 1 and df.fg2a[0] == 2


def test_and_one_is_one_possession():
    df, _ = game(shot(700, A, 1, True), Event(1, 700, FOUL, B, 11, 1), ft(700, A, 1, True),
                 shot(680, B, 11, True))
    assert seq(df)[:2] == [("A", 3), ("B", 2)]


def test_missed_and_one_rebounded_by_offence_continues():
    df, _ = game(shot(700, A, 1, True), Event(1, 700, FOUL, B, 11, 1), ft(700, A, 1, False),
                 Event(1, 698, REB, A, 2), shot(690, A, 2, True), shot(670, B, 11, True))
    assert seq(df)[:2] == [("A", 4), ("B", 2)]


def test_flagrant_free_throws_keep_the_ball():
    df, _ = game(Event(1, 700, FOUL, B, 11, 1, flavour=RETAIN), ft(700, A, 1, True, 1, 2, RETAIN),
                 ft(700, A, 1, True, 2, 2, RETAIN), shot(690, A, 2, True), shot(670, B, 11, True))
    assert seq(df)[:2] == [("A", 4), ("B", 2)]


def test_technical_free_throw_belongs_to_no_possession():
    df, p = game(shot(700, A, 1, True), ft(690, A, 1, True, fl=TECH), shot(680, B, 11, True))
    assert seq(df)[:2] == [("A", 2), ("B", 2)]
    assert p.audit["tech_pts"] == 1
    assert p.audit["score"] == {str(A): 3, str(B): 2}


def test_free_throws_credit_the_lineup_at_the_foul():
    df, _ = game(Event(1, 700, FOUL, B, 11, 1), ft(700, A, 1, True, 1, 2),
                 Event(1, 700, SUB, A, 5, 6), Event(1, 700, SUB, B, 15, 16),
                 ft(700, A, 1, True, 2, 2), shot(680, B, 16, True))
    first, second = df.iloc[0], df.iloc[1]
    assert list(first[["o1", "o2", "o3", "o4", "o5"]]) == AS
    assert list(first[["d1", "d2", "d3", "d4", "d5"]]) == BS
    assert 6 in list(second[["d1", "d2", "d3", "d4", "d5"]])
    assert 16 in list(second[["o1", "o2", "o3", "o4", "o5"]])


def test_lost_jump_ball_changes_possession():
    df, _ = game(shot(700, A, 1, True), Event(1, 690, JUMP, A, 1, 11, 2), shot(680, A, 1, True))
    assert seq(df)[:3] == [("A", 2), ("B", 0), ("A", 2)]


def test_heave_with_two_seconds_left_only_counts_if_it_scores():
    miss, _ = game(shot(1.5, A, 1, True), shot(0.5, B, 11, False, 3))
    hit, _ = game(shot(1.5, A, 1, True), shot(0.5, B, 11, True, 3))
    assert seq(miss) == [("A", 2)]
    assert seq(hit) == [("A", 2), ("B", 3)]


def test_margin_is_from_the_offences_side():
    df, _ = game(shot(700, A, 1, True, 3), shot(680, B, 11, True), shot(660, A, 1, True))
    assert list(df.margin[:3]) == [0, -3, 1]


def test_silent_player_is_inferred_from_the_previous_period():
    """Player 5 does nothing in period 2; he finished period 1 on the floor."""
    evs = [Event(1, 720.0, START)]
    evs += [Event(1, 719.0, FOUL, A, p) for p in AS] + [Event(1, 719.0, FOUL, B, p) for p in BS]
    evs += [shot(700, A, 1, True), Event(1, 0.0, END), Event(2, 720.0, START)]
    evs += [Event(2, 700.0, FOUL, A, p) for p in AS[:4]] + [Event(2, 700.0, FOUL, B, p) for p in BS]
    evs += [Event(2, 600.0, SHOT, A, 1, value=2, made=True), Event(2, 0.0, END)]
    team = {**dict.fromkeys(AS + [6], A), **dict.fromkeys(BS, B)}
    p = parse_game(GameEvents("0020000001", evs, A, B, team, {}, None))
    df = pd.DataFrame(p.poss, columns=POSS_COLUMNS)
    last = df[(df.period == 2) & (df.off_team == A)].iloc[0]
    assert list(last[["o1", "o2", "o3", "o4", "o5"]]) == AS
    assert p.audit["starter_guesses"] == 1


# ------------------------------------------------------------- real games ---

def _rows(name, cols):
    with gzip.open(FIX / f"{name}.csv.gz", "rt") as f:
        df = pd.read_csv(f, low_memory=False)[cols]
    return df, list(df.itertuples(index=False, name=None))


def _load(name):
    if name == "cdn":
        return parse_cdn("0042300405", _rows("cdn", CDN_COLUMNS)[1])
    if name == "v2":
        return parse_v2("0042300405", _rows("v2", V2_COLUMNS)[1])
    df, rows = _rows("v3", V3_COLUMNS)
    roster = v3_roster(df[["personId", "teamId", "playerName", "playerNameI"]]
                       .itertuples(index=False, name=None))
    return parse_v3("0042500401", rows, roster)


@pytest.mark.parametrize("name", ["v2", "cdn", "v3"])
def test_real_game_reconciles(name):
    p = parse_game(_load(name))
    assert p.audit["score_diff"] == 0
    assert p.audit.get("bad_lineups", 0) == 0
    assert p.audit["ghost_events"] == 0
    assert p.audit["pts"] + p.audit["tech_pts"] == sum(p.audit["score"].values())
    assert 170 < p.audit["poss"] < 240
    by_team = pd.DataFrame(p.poss, columns=POSS_COLUMNS).groupby("off_team").size()
    assert abs(by_team.iloc[0] - by_team.iloc[1]) <= 4


def test_two_independent_feeds_agree_on_every_lineup():
    a, b = (parse_game(_load(n)) for n in ("v2", "cdn"))
    cols = POSS_COLUMNS[8:18] + ["pts"]
    key = lambda p: pd.DataFrame(p.poss, columns=POSS_COLUMNS).groupby(cols).size()
    x, y = key(a).align(key(b), fill_value=0)
    assert (x - y).abs().sum() <= 2


@pytest.mark.parametrize("name", ["v2", "cdn", "v3"])
def test_plus_minus_matches_the_official_box_score(name):
    p = parse_game(_load(name))
    df = pd.DataFrame(p.poss, columns=POSS_COLUMNS)
    pm = {}
    for r in df.itertuples(index=False):
        for q in r[8:13]:
            pm[q] = pm.get(q, 0) + r.pts
        for q in r[13:18]:
            pm[q] = pm.get(q, 0) - r.pts
    off = pd.read_csv(FIX / f"official_{p.game_id}.csv", dtype={"game_id": str})
    off = off[off.minutes.notna()]
    gap = [abs(pm.get(r.person_id, 0) - r.plus_minus_points) for r in off.itertuples()]
    assert max(gap) <= 2 + p.audit["tech_pts"]
    pts = {r[1]: r[5] for r in p.box}
    assert all(pts.get(r.person_id, 0) == r.points for r in off.itertuples())


def test_split_hornets_franchise_ids():
    g = parse_v2("0029600025", _rows("v2_hornets", V2_COLUMNS)[1])
    assert {e.team for e in g.events if e.kind in (SHOT, FT, TOV, REB)} <= {0, g.home, g.away}
    assert parse_game(g).audit["score_diff"] == 0


def test_duplicate_rows_are_dropped():
    _, rows = _rows("v2", V2_COLUMNS)
    made = next(r for r in rows if r[2] == 1)
    i = rows.index(made)
    doubled = rows[: i + 1] + [made] + rows[i + 1:]
    assert parse_game(parse_v2("0042300405", doubled)).audit["score_diff"] == 0


# --------------------------------------------- scrambled rows, found in the wild ---

def _repaired(*events):
    from fablerapm.events import _repair_order
    return _repair_order(list(events))


def test_held_ball_turnover_is_one_change_of_possession():
    df, _ = game(shot(700, A, 1, True), Event(1, 690, JUMP, A, 11, 1, 2),
                 Event(1, 688, TOV, B, 11, 1), shot(680, A, 1, True))
    assert seq(df)[:3] == [("A", 2), ("B", 0), ("A", 2)]
    assert df.tov[1] == 1 and len(df) == 4


def test_reversed_free_throws_are_one_trip():
    evs = _repaired(Event(1, 700, FOUL, B, 11, 1), ft(700, A, 1, True, 2, 2),
                    ft(700, A, 1, True, 1, 2), shot(680, B, 11, True))
    df, _ = game(*evs)
    assert seq(df)[:2] == [("A", 2), ("B", 2)]


def test_tip_in_listed_before_its_rebound():
    made = _repaired(shot(700, A, 1, False), shot(699, A, 2, True), Event(1, 699, REB, A, 2),
                     shot(680, B, 11, True))
    df, p = game(*made)
    assert seq(df)[:2] == [("A", 2), ("B", 2)] and df.oreb[0] == 1
    missed = _repaired(shot(700, A, 1, False), shot(699, A, 2, False), Event(1, 699, REB, A, 2),
                       Event(1, 697, REB, B, 11), shot(680, B, 11, True))
    df, _ = game(*missed)
    assert seq(df)[:2] == [("A", 0), ("B", 2)] and df.oreb[0] == 1


def test_own_rebound_of_a_real_miss_is_left_alone():
    evs = [shot(700, A, 1, False), Event(1, 698, REB, A, 1), shot(697, A, 1, True)]
    assert _repaired(*evs) == evs


@pytest.mark.parametrize("ft_sec", [699, 701])
def test_and_one_off_by_a_second(ft_sec):
    evs = sorted([shot(700, A, 1, True), Event(1, ft_sec, FOUL, B, 11, 1), ft(ft_sec, A, 1, True)],
                 key=lambda e: -e.sec)
    df, _ = game(*_repaired(*evs), shot(680, B, 11, True))
    assert seq(df)[:2] == [("A", 3), ("B", 2)]


def test_stored_counts_do_not_overflow(tmp_path):
    """A starter's offensive plus defensive possessions exceed 127."""
    from fablerapm.build import _shrink, load, season_dir
    d = season_dir(tmp_path, "2020-21")
    d.mkdir(parents=True)
    _shrink(pd.DataFrame({"game_id": ["1"], "off_poss": [100], "def_poss": [100]})).to_parquet(
        d / "box.parquet")
    b = load(tmp_path, ["2020-21"], "box")
    assert (b.off_poss + b.def_poss).iloc[0] == 200
