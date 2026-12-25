"""Canonical events -> possessions with exact ten-man lineups.

Design goals, in order: never silently mis-attribute, never drop a game over
one bad row, and leave an audit trail. The parser is a small state machine
that never raises on odd play-by-play; it repairs, counts the repair, and
the counts go in the build manifest.

Possession conventions
----------------------
* A possession ends on a made field goal (or its and-one), a made final free
  throw, a defensive rebound, a turnover, a lost jump ball, or the end of the
  period. Possession alternates except where the rules hand the ball back
  (flagrant, clear path, away-from-play, inbound and take fouls).
* A possession starting with <= 2 seconds on the clock counts only if it
  produced points or a trip to the line (same convention as pbpstats.com).
* Offensive rebounds extend a possession; they do not start one.
* Each possession has ONE lineup matchup: the ten players on the floor for its
  last offensive action. For free throws that is the moment of the *foul*,
  not of the shots, so mass substitutions between free throws do not move
  credit to players who had nothing to do with the play.
* Technical free throws belong to no possession. They are tallied per game so
  scores still reconcile, but say nothing about who was playing well.
"""

from __future__ import annotations

from .events import (
    END, FOUL, FT, JUMP, NORMAL, REB, RETAIN, SHOT, START, SUB, TECH, TOV,
    GameEvents,
)

POSS_COLUMNS = [
    "game_id", "period", "start_sec", "end_sec", "margin", "home_off",
    "off_team", "def_team",
    "o1", "o2", "o3", "o4", "o5", "d1", "d2", "d3", "d4", "d5",
    "pts", "fg2a", "fg2m", "fg3a", "fg3m", "fta", "ftm", "oreb", "tov",
]
SHOT_COLUMNS = ["game_id", "poss", "shooter", "value", "made", "rim", "dist"]
BOX_STATS = [
    "pts", "fg2a", "fg2m", "fg3a", "fg3m", "rima", "rimm", "fta", "ftm",
    "oreb", "dreb", "ast", "ast3", "astd", "stl", "blk", "tov", "pf", "ofd",
]
BOX_COLUMNS = ["game_id", "player_id", "team_id", "off_poss", "def_poss"] + BOX_STATS


class _Poss:
    __slots__ = ("off", "start", "margin", "pts", "fg2a", "fg2m", "fg3a", "fg3m",
                 "fta", "ftm", "oreb", "tov", "lineup", "shots", "active")

    def __init__(self, off, start, margin):
        self.off = off
        self.start = start
        self.margin = margin  # home minus away at the start
        self.pts = self.fg2a = self.fg2m = self.fg3a = self.fg3m = 0
        self.fta = self.ftm = self.oreb = self.tov = 0
        self.lineup = None
        self.shots = []
        self.active = False


class ParsedGame:
    def __init__(self, game_id):
        self.game_id = game_id
        self.poss: list[tuple] = []
        self.shots: list[tuple] = []
        self.box: list[tuple] = []
        self.audit: dict = {}


def _activity(e):
    """Players whose involvement proves they were on the floor."""
    if e.kind in (SHOT, REB, TOV, JUMP):
        return (e.p1, e.p2, e.p3)
    if e.kind == FOUL and e.flavour != TECH:
        return (e.p1, e.p2)
    if e.kind == FT and e.flavour != TECH:
        return (e.p1,)
    return ()


def infer_starters(events, team_of, teams, prev_floor, totals, out_of_game):
    """Who started this period? Play-by-play never says directly.

    A player who does something, or is subbed out, before ever being subbed
    in must have started. A player who plays a whole period without a single
    event leaves a hole; fill it with whoever finished the previous period,
    then with whoever is most involved in the game overall. Returns
    ({team: set}, number of guesses).
    """
    first_act: dict[int, tuple] = {}
    first_in: dict[int, tuple] = {}
    first_out: dict[int, tuple] = {}
    for i, e in enumerate(events):
        if e.kind == SUB:
            if e.p1:
                first_out.setdefault(e.p1, (i, e.sec))
            if e.p2:
                first_in.setdefault(e.p2, (i, e.sec))
        else:
            for p in _activity(e):
                if p:
                    first_act.setdefault(p, (i, e.sec))
    guesses = 0
    starters = {}
    for team in teams:
        sure, late = [], []
        for p in set(first_act) | set(first_out):
            if team_of.get(p) != team:
                continue
            a = min(x for x in (first_act.get(p), first_out.get(p)) if x is not None)
            s = first_in.get(p)
            if s is None or a[0] < s[0]:
                # activity listed just before the sub-in at the same second
                # is a row-order glitch, unless he was subbed out first
                same_tick = s is not None and a[1] == s[1] and first_out.get(p) != a
                (late if same_tick else sure).append((a, p))
        sure.sort()
        chosen = [p for _, p in sure]
        if len(chosen) > 5:
            guesses += len(chosen) - 5
            prev = prev_floor.get(team, set())
            # keep unambiguous players: no later sub-in, then prior floor
            chosen.sort(key=lambda p: (p in first_in, p not in prev))
            chosen = chosen[:5]
        elif len(chosen) < 5:
            pool = [p for p, t in team_of.items()
                    if t == team and p not in chosen and p not in out_of_game]
            prev = prev_floor.get(team, set())
            late_ids = {p for _, p in late}
            pool = [p for p in pool if p not in first_in or p in late_ids]
            pool.sort(key=lambda p: (p not in late_ids, p not in prev, -totals.get(p, 0)))
            need = 5 - len(chosen)
            guesses += need
            chosen += pool[:need]
        starters[team] = set(chosen)
    return starters, guesses


def parse_game(g: GameEvents) -> ParsedGame:
    out = ParsedGame(g.game_id)
    teams = (g.home, g.away)
    team_of = g.player_team
    other = {g.home: g.away, g.away: g.home}
    audit = {"starter_guesses": 0, "sub_repairs": 0, "ghost_events": 0,
             "forced_switches": 0, "events": len(g.events)}
    if not g.home or not g.away:
        raise ValueError("could not identify two teams")

    totals: dict[int, int] = {}
    for e in g.events:
        for p in _activity(e):
            if p:
                totals[p] = totals.get(p, 0) + 1
    fouls: dict[int, int] = {}
    fouled_out: set[int] = set()

    box: dict[int, dict] = {}

    def b(p):
        s = box.get(p)
        if s is None:
            s = box[p] = dict.fromkeys(BOX_STATS, 0)
            s["off_poss"] = s["def_poss"] = 0
        return s

    score = {g.home: 0, g.away: 0}
    tech = {g.home: 0, g.away: 0}
    prev_floor: dict[int, set] = {}
    periods = sorted({e.period for e in g.events if e.period > 0})

    for period in periods:
        evs = [e for e in g.events if e.period == period]
        plen = 720.0 if period <= 4 else 300.0
        floor, guesses = infer_starters(evs, team_of, teams, prev_floor, totals, fouled_out)
        audit["starter_guesses"] += guesses
        cur = _Poss(None, plen, score[g.home] - score[g.away])
        pending = None      # team whose live miss awaits a rebound
        hold = False        # made basket waiting for its and-one
        foul_at = None      # (sec, lineup) of the latest live-ball foul

        def snap():
            return (tuple(sorted(floor[g.home])), tuple(sorted(floor[g.away])))

        def close(sec, counted=True):
            """Finish ``cur``; the other team is expected to have it next."""
            nonlocal cur, pending, hold
            c = cur
            if c.off is not None and counted:
                if c.start > 2 or c.pts or c.fta:
                    lu = c.lineup or snap()
                    home_off = c.off == g.home
                    o, d = (lu[0], lu[1]) if home_off else (lu[1], lu[0])
                    if len(o) == 5 and len(d) == 5:
                        k = len(out.poss)
                        out.poss.append((
                            g.game_id, period, c.start, sec,
                            c.margin if home_off else -c.margin, home_off,
                            c.off, other[c.off], *o, *d,
                            c.pts, c.fg2a, c.fg2m, c.fg3a, c.fg3m,
                            c.fta, c.ftm, c.oreb, c.tov))
                        for s in c.shots:
                            out.shots.append((g.game_id, k) + s)
                        for p in o:
                            b(p)["off_poss"] += 1
                        for p in d:
                            b(p)["def_poss"] += 1
                    else:
                        audit["bad_lineups"] = audit.get("bad_lineups", 0) + 1
                        audit["lost_points"] = audit.get("lost_points", 0) + c.pts
                elif c.pts:
                    audit["lost_points"] = audit.get("lost_points", 0) + c.pts
            nxt = other[c.off] if c.off is not None else None
            cur = _Poss(nxt, sec, score[g.home] - score[g.away])
            pending = None
            hold = False

        def offense_is(team, sec):
            """Make ``team`` the offense, closing a stale possession if needed."""
            nonlocal cur
            if cur.off is None:
                cur.off = team
            elif cur.off != team:
                if cur.active or cur.start - sec > 0:
                    audit["forced_switches"] += 1
                    close(sec)
                else:
                    # nothing happened since the last change: the feed simply
                    # handed the ball back (e.g. an overturned call)
                    cur = _Poss(team, cur.start, cur.margin)
            cur.active = True

        n = len(evs)
        for i, e in enumerate(evs):
            k = e.kind
            if k == SUB:
                team = e.team or team_of.get(e.p1) or team_of.get(e.p2)
                f = floor.get(team)
                if f is None:
                    continue
                f.discard(e.p1)
                if e.p2:
                    f.add(e.p2)
                if i + 1 < n and evs[i + 1].kind == SUB:
                    continue  # judge the batch, not each half of a swap
                for t in teams:
                    if len(floor[t]) != 5:
                        audit["sub_repairs"] += 1
                        _repair(floor[t], t, evs, i, team_of, fouled_out)
                continue

            if k in (SHOT, FT, TOV) and e.team not in other:
                e.team = team_of.get(e.p1) or (cur.off if k == TOV else 0)
                if e.team not in other:
                    audit["unattributed"] = audit.get("unattributed", 0) + 1
                    continue
            for p in _activity(e):
                if p and p not in floor[g.home] and p not in floor[g.away]:
                    audit["ghost_events"] += 1

            if k == SHOT:
                offense_is(e.team, e.sec)
                cur.lineup = snap()
                three = e.value == 3
                made = e.made
                cur.fg3a += three
                cur.fg2a += not three
                cur.shots.append((e.p1, e.value, made, e.rim, e.dist))
                if e.p1:
                    s = b(e.p1)
                    s["fg3a" if three else "fg2a"] += 1
                    if e.rim:
                        s["rima"] += 1
                    if made:
                        s["fg3m" if three else "fg2m"] += 1
                        s["pts"] += e.value
                        if e.rim:
                            s["rimm"] += 1
                        if e.p2:
                            s["astd"] += 1
                if made:
                    cur.fg3m += three
                    cur.fg2m += not three
                    cur.pts += e.value
                    score[e.team] += e.value
                    if e.p2:
                        s = b(e.p2)
                        s["ast"] += 1
                        s["ast3"] += three
                    pending = None
                    hold = _has_and_one(evs, i, e)
                    if not hold:
                        close(e.sec)
                else:
                    if e.p3:
                        b(e.p3)["blk"] += 1
                    pending = e.team
            elif k == FT:
                if e.made:
                    score[e.team] += 1
                if e.p1:
                    s = b(e.p1)
                    s["fta"] += 1
                    s["ftm"] += e.made
                    s["pts"] += e.made
                if e.flavour == TECH:
                    tech[e.team] += e.made
                    if cur.start == e.sec and not cur.active:
                        cur.margin = score[g.home] - score[g.away]
                    continue
                offense_is(e.team, e.sec)
                cur.fta += 1
                cur.ftm += e.made
                cur.pts += e.made
                cur.shots.append((e.p1, 1, e.made, False, -1))
                if not hold:
                    cur.lineup = (foul_at[1] if foul_at and foul_at[0] == e.sec
                                  else cur.lineup if cur.lineup and e.ft_n > 1 else snap())
                pending = None
                if e.ft_n >= e.ft_of and e.flavour == NORMAL:
                    if e.made:
                        close(e.sec)
                    else:
                        pending = e.team
                elif e.ft_n >= e.ft_of:
                    hold = False
            elif k == REB:
                if pending is None:
                    continue  # dead-ball placeholder after a non-final FT etc.
                if e.team not in other:
                    continue
                if e.team == pending:
                    # a team rebound at the horn is bookkeeping, not a rebound
                    if e.p1 or e.sec > 0:
                        cur.oreb += 1
                    if e.p1:
                        b(e.p1)["oreb"] += 1
                    pending = None
                    hold = False
                else:
                    if e.p1:
                        b(e.p1)["dreb"] += 1
                    if e.p1 or e.sec > 0:
                        close(e.sec)
            elif k == TOV:
                offense_is(e.team, e.sec)
                cur.tov += 1
                cur.lineup = snap()
                if e.p1:
                    b(e.p1)["tov"] += 1
                if e.p2:
                    b(e.p2)["stl"] += 1
                close(e.sec)
            elif k == FOUL:
                if e.flavour != TECH:
                    foul_at = (e.sec, snap())
                    if e.p1:
                        b(e.p1)["pf"] += 1
                        fouls[e.p1] = fouls.get(e.p1, 0) + 1
                        if fouls[e.p1] >= 6:
                            fouled_out.add(e.p1)
                    if e.p2 and e.offensive:
                        b(e.p2)["ofd"] += 1
            elif k == JUMP:
                if e.team in other and cur.off is not None and e.sec < plen:
                    if e.team != cur.off:
                        if _turnover_follows(evs, i, cur.off):
                            continue  # held ball: the turnover row ends it
                        if cur.active or cur.start - e.sec > 0:
                            close(e.sec)
                        else:
                            cur = _Poss(e.team, cur.start, cur.margin)
                    elif pending == e.team:
                        pending = None
            elif k == END:
                break
        if cur.off is not None and (cur.active or cur.start > 2):
            close(0.0)
        prev_floor = {t: set(floor[t]) for t in teams}

    out.box = [
        (g.game_id, p, team_of.get(p, 0), s["off_poss"], s["def_poss"],
         *(s[c] for c in BOX_STATS))
        for p, s in box.items()
    ]
    audit["periods"] = len(periods)
    audit["poss"] = len(out.poss)
    audit["pts"] = sum(r[18] for r in out.poss)
    audit["tech_pts"] = sum(tech.values())
    audit["score"] = {str(t): score[t] for t in teams}
    if g.final_score:
        audit["official"] = {str(t): g.final_score[t] for t in teams}
        audit["score_diff"] = sum(abs(score[t] - g.final_score[t]) for t in teams)
    out.audit = audit
    return out


def _turnover_follows(evs, i, team) -> bool:
    """Is this jump ball the first half of a held-ball turnover by ``team``?

    Feeds list the tip first and the "lost ball" for the same play after it,
    sometimes a few seconds later on the clock.
    """
    for e in evs[i + 1:]:
        if evs[i].sec - e.sec > 10:
            return False
        if e.kind == TOV:
            return e.team == team
        if e.kind != SUB:
            return False
    return False


def _has_and_one(evs, i, shot) -> bool:
    """Is a free throw for this made basket still to come at the same clock?"""
    for e in evs[i + 1:]:
        if e.sec != shot.sec:
            return False
        if e.kind == FT and e.flavour != TECH and e.team == shot.team:
            return e.ft_of == 1 or e.p1 == shot.p1
        if e.kind in (SHOT, TOV) or (e.kind == REB and e.team != shot.team):
            return False
    return False


def _repair(floor, team, evs, i, team_of, unavailable):
    """Bring a team back to five players after an impossible substitution.

    Uses the future: whoever acts next without a sub-in is on the floor;
    whoever is subbed in later is not.
    """
    on, off = [], set()
    for e in evs[i + 1:]:
        if e.kind == SUB:
            if e.p2 and e.p2 not in on:
                off.add(e.p2)
            if e.p1 and e.p1 not in off and e.p1 not in on:
                on.append(e.p1)
        else:
            for p in _activity(e):
                if p and p not in off and p not in on:
                    on.append(p)
    on = [p for p in on if team_of.get(p) == team]
    while len(floor) > 5:
        idle = [p for p in floor if p not in on]
        floor.discard(sorted(idle or floor, key=lambda p: (p not in off, p))[0])
    for p in on:
        if len(floor) >= 5:
            break
        floor.add(p)
    if len(floor) < 5:
        for p, t in team_of.items():
            if len(floor) >= 5:
                break
            if t == team and p not in floor and p not in off and p not in unavailable:
                floor.add(p)
