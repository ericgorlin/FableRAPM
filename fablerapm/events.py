"""Adapters: raw NBA play-by-play feeds -> one canonical event stream.

Three feeds are supported because none covers everything:

``cdn``  cdn.nba.com live-data feed (2020-21 .. today). The cleanest:
         explicit order numbers, tenths of a second, player ids everywhere.
``v2``   stats.nba.com ``playbyplayv2`` (1996-97 .. 2024-25), the only
         source before 2020. Rows are sometimes out of order.
``v3``   stats.nba.com ``playbyplayv3``. Names helpers (assists, players
         subbed in) only in free text, so it is used just for games the
         other two are missing.

Everything downstream (``parse.py``) sees only :class:`Event`, so feeds can
be parsed independently and compared game by game -- which is the strongest
end-to-end check this project has on lineups and possessions.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterable

# event kinds
SHOT, FT, REB, TOV, FOUL, SUB, JUMP, START, END = range(9)

# free-throw / foul flavours. Anything but NORMAL leaves the ball with the
# shooting team afterwards; TECH is not part of any possession at all.
NORMAL, TECH, RETAIN = range(3)


class Event:
    """One play-by-play event.

    ``p1`` is the actor (shooter, rebounder, player turning it over, fouler,
    player subbed OUT), ``p2`` the helper (assister, stealer, fouled player,
    player subbed IN) and ``p3`` the blocker / jump-ball recoverer. Player
    ids are 0 when absent or when the event belongs to a team.
    """

    __slots__ = (
        "period", "sec", "kind", "team", "p1", "p2", "p3",
        "value", "made", "ft_n", "ft_of", "flavour", "rim", "dist", "offensive",
    )

    def __init__(self, period, sec, kind, team=0, p1=0, p2=0, p3=0, value=0,
                 made=False, ft_n=0, ft_of=0, flavour=NORMAL, rim=False,
                 dist=-1, offensive=False):
        self.period = period
        self.sec = sec
        self.kind = kind
        self.team = team
        self.p1 = p1
        self.p2 = p2
        self.p3 = p3
        self.value = value
        self.made = made
        self.ft_n = ft_n
        self.ft_of = ft_of
        self.flavour = flavour
        self.rim = rim
        self.dist = dist
        self.offensive = offensive

    def __repr__(self):
        name = "SHOT FT REB TOV FOUL SUB JUMP START END".split()[self.kind]
        return (f"<{name} P{self.period} {self.sec:g}s team={self.team} "
                f"p=({self.p1},{self.p2},{self.p3}) made={self.made} "
                f"v={self.value} ft={self.ft_n}/{self.ft_of} fl={self.flavour}>")


class GameEvents:
    """Canonical events of one game plus identity information."""

    def __init__(self, game_id: str, events: list[Event], home: int, away: int,
                 player_team: dict[int, int], names: dict[int, str],
                 final_score: dict[int, int] | None):
        self.game_id = game_id
        self.events = events
        self.home = home
        self.away = away
        self.player_team = player_team
        self.names = names
        # official running score carried by the feed itself; independent of
        # our own point counting and used to audit it
        self.final_score = final_score


def _int(v) -> int:
    if v is None or v == "" or (isinstance(v, float) and math.isnan(v)):
        return 0
    return int(float(v))


def _str(v) -> str:
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else str(v)


# --------------------------------------------------------------------- v2 ---

V2_COLUMNS = [
    "GAME_ID", "EVENTNUM", "EVENTMSGTYPE", "EVENTMSGACTIONTYPE", "PERIOD",
    "PCTIMESTRING", "HOMEDESCRIPTION", "NEUTRALDESCRIPTION",
    "VISITORDESCRIPTION", "SCORE", "PERSON1TYPE", "PLAYER1_ID", "PLAYER1_NAME",
    "PLAYER1_TEAM_ID", "PERSON2TYPE", "PLAYER2_ID", "PLAYER2_NAME",
    "PLAYER2_TEAM_ID", "PERSON3TYPE", "PLAYER3_ID", "PLAYER3_NAME",
    "PLAYER3_TEAM_ID",
]

_V2_TECH_FOULS = {11, 12, 13, 16, 17, 18, 19, 25, 30}
_V2_FLAGRANT = {14, 15}
# inbound, away-from-play, clear path, transition take
_V2_RETAIN_FOULS = {5, 6, 9, 31} | _V2_FLAGRANT
_V2_OFFENSIVE_FOULS = {4, 26}
_V2_FT = {  # action type -> (n, of, flavour)
    10: (1, 1, NORMAL), 11: (1, 2, NORMAL), 12: (2, 2, NORMAL),
    13: (1, 3, NORMAL), 14: (2, 3, NORMAL), 15: (3, 3, NORMAL),
    16: (1, 1, TECH), 17: (1, 1, RETAIN), 18: (1, 2, RETAIN), 19: (2, 2, RETAIN),
    20: (1, 1, RETAIN), 21: (1, 2, TECH), 22: (2, 2, TECH),
    25: (1, 2, RETAIN), 26: (2, 2, RETAIN),
    27: (1, 3, RETAIN), 28: (2, 3, RETAIN), 29: (3, 3, RETAIN),
}
_FT_OF = re.compile(r"(\d) of (\d)")
_DIST = re.compile(r"(\d+)'")
_RIM = re.compile(r"layup|dunk|tip|finger roll|putback", re.I)


def _is_team_id(v: int) -> bool:
    return 1610612700 < v < 1612709999


# The original Charlotte Hornets' records are split between today's
# Charlotte and New Orleans franchise ids, sometimes within one game.
_CHA, _NOP = 1610612766, 1610612740

# Two 1996-97 players appear in the feed under ids used nowhere else.
_V2_ALIAS = {775: 511, 471: 1489}     # Melvin Booker, Lionel Simmons


def parse_v2(game_id: str, rows: Iterable[tuple]) -> GameEvents:
    """``rows`` are tuples in :data:`V2_COLUMNS` order, in feed order."""
    events: list[tuple] = []
    player_team: dict[int, int] = {}
    votes: dict[int, dict[int, int]] = {}
    names: dict[int, str] = {}
    sides: dict[int, dict[str, int]] = {}
    score = None
    seen = set()

    for i, r in enumerate(rows):
        # the source contains some rows twice; same number AND same text
        key = (_int(r[1]), _int(r[2]), _int(r[4]), _str(r[5]), _str(r[6]), _str(r[8]))
        if key in seen:
            continue
        seen.add(key)
        (_, _num, typ, act, period, clock, hd, nd, vd, sc,
         t1, p1, n1, tm1, t2, p2, n2, tm2, t3, p3, n3, tm3) = r
        typ, act, period = _int(typ), _int(act), _int(period)
        p1, p2, p3 = _int(p1), _int(p2), _int(p3)
        tm1, tm2, tm3 = _int(tm1), _int(tm2), _int(tm3)
        t1, t2, t3 = _int(t1), _int(t2), _int(t3)
        p1, p2, p3 = (_V2_ALIAS.get(p, p) for p in (p1, p2, p3))
        for p, n, tm, t in ((p1, n1, tm1, t1), (p2, n2, tm2, t2), (p3, n3, tm3, t3)):
            if _is_team_id(p) and t in (2, 3):
                sides.setdefault(p, {}).setdefault("ha"[t == 3], 0)
                sides[p]["ha"[t == 3]] += 1
            elif p and tm and t in (4, 5):
                v = votes.setdefault(p, {})
                v[tm] = v.get(tm, 0) + 1
                s = sides.setdefault(tm, {})
                s["ha"[t == 5]] = s.get("ha"[t == 5], 0) + 1
                if n and p not in names:
                    names[p] = _str(n).strip()
        # team events carry the team id in the player slot
        team = tm1 or (p1 if _is_team_id(p1) else 0)
        if _is_team_id(p1) or t1 in (2, 3, 6, 7):
            p1 = 0
        if _is_team_id(p2) or t2 in (2, 3, 6, 7):
            p2 = 0
        if _is_team_id(p3) or t3 in (2, 3, 6, 7):
            p3 = 0
        mm, _, ss = _str(clock).partition(":")
        try:
            sec = int(mm) * 60 + float(ss or 0)
        except ValueError:
            continue
        sc = _str(sc)
        if " - " in sc:
            a, _, h = sc.partition(" - ")
            try:
                a, h = int(a), int(h)
            except ValueError:
                pass
            else:
                if score is None or a + h >= sum(score):
                    score = (a, h)
        desc = f"{_str(hd)} {_str(vd)}"

        ev = None
        if typ in (1, 2):
            m = _DIST.search(desc)
            ev = Event(period, sec, SHOT, team, p1,
                       p2 if typ == 1 else 0, p3 if typ == 2 else 0,
                       value=3 if "3PT" in desc else 2, made=typ == 1,
                       rim=bool(_RIM.search(desc)), dist=int(m.group(1)) if m else -1)
        elif typ == 3:
            n, of, fl = _V2_FT.get(act, (1, 1, NORMAL))
            low = desc.lower()
            if "technical" in low:
                fl = TECH
            elif "flagrant" in low or "clear path" in low:
                fl = RETAIN
            m = _FT_OF.search(desc)
            if m:
                n, of = int(m.group(1)), int(m.group(2))
            ev = Event(period, sec, FT, team, p1, value=1,
                       made="MISS" not in desc, ft_n=n, ft_of=of, flavour=fl)
        elif typ == 4:
            ev = Event(period, sec, REB, team, p1)
        elif typ == 5:
            # rows labelled "No Turnover" are real: the box score counts them
            ev = Event(period, sec, TOV, team, p1, p2, value=act)
        elif typ == 6:
            fl = (TECH if act in _V2_TECH_FOULS
                  else RETAIN if act in _V2_RETAIN_FOULS else NORMAL)
            ev = Event(period, sec, FOUL, team, p1, p2, value=act, flavour=fl,
                       offensive=act in _V2_OFFENSIVE_FOULS)
            if act == 10 and p2 and tm2:    # double foul: one row, two fouls
                events.append((i, ev))
                ev.p2 = 0
                ev = Event(period, sec, FOUL, tm2, p2, value=act)
        elif typ == 8:
            if not (p1 or p2):
                continue
            ev = Event(period, sec, SUB, team or tm2, p1, p2)
        elif typ == 10:
            ev = Event(period, sec, JUMP, tm3 or (_int(r[19]) if _is_team_id(_int(r[19])) else 0),
                       p1, p2, p3)
        elif typ == 12:
            ev = Event(period, 720.0 if period <= 4 else 300.0, START)
        elif typ == 13:
            ev = Event(period, 0.0, END)
        if ev is not None:
            events.append((i, ev))

    for p, v in votes.items():
        player_team[p] = max(v, key=v.get)
    home, away = _home_away(sides)
    final = {away: score[0], home: score[1]} if score and home and away else None
    # Late corrections are appended out of sequence, but keep the right
    # clock: a stable sort on (period, clock) puts them back.
    events.sort(key=lambda t: (t[1].period, -t[1].sec,
                               0 if t[1].kind == START else 2 if t[1].kind == END else 1,
                               t[0]))
    evs = [e for _, e in events]
    if _CHA in (home, away) and _NOP not in (home, away):
        for e in evs:
            if e.team == _NOP:
                e.team = _CHA
    evs = _repair_order(evs)
    _classify_trips(evs)
    return GameEvents(game_id, evs, home, away, player_team, names, final)


def _repair_order(evs: list[Event]) -> list[Event]:
    """Undo three kinds of scrambling found in the stats.nba.com feeds.

    Each is recognised by a sequence that cannot happen in a real game, so
    correctly ordered plays are never touched.
    """
    evs = list(evs)
    n = len(evs)
    near = lambda a, b: a.period == b.period and abs(a.sec - b.sec) <= 2

    # 1. Free throw 2 of 2 listed before 1 of 2 (common in 2017-18).
    trips: dict[tuple, list[int]] = {}
    for i, e in enumerate(evs):
        if e.kind == FT and e.ft_of > 1:
            trips.setdefault((e.period, e.sec, e.p1, e.ft_of, e.flavour), []).append(i)
    for (_, _, _, of, _), slots in trips.items():
        if len(slots) == of:
            for i, e in zip(slots, sorted((evs[i] for i in slots), key=lambda e: e.ft_n)):
                evs[i] = e

    # 2. A tip-in listed before the offensive rebound that made it possible.
    i = 0
    open_miss = None       # index of a miss nobody has rebounded yet
    while i < n:
        e = evs[i]
        if e.kind in (SHOT, FT) and e.flavour != TECH:
            if e.kind == SHOT and open_miss is not None and evs[open_miss].team == e.team:
                j = i + 1
                while j < n and evs[j].kind == SUB:
                    j += 1
                if (j < n and evs[j].kind == REB and evs[j].p1 and evs[j].p1 == e.p1
                        and near(evs[j], e)):
                    evs.insert(i, evs.pop(j))
                    i += 1
                    e = evs[i]
            missed = not e.made and (e.kind == SHOT or e.ft_n == e.ft_of)
            open_miss = i if missed else None
        elif e.kind in (REB, TOV, JUMP, START, END):
            open_miss = None
        i += 1

    # 3. An and-one stamped a second or two away from its basket.
    for i, e in enumerate(evs):
        if e.kind != FT or e.ft_of != 1 or e.flavour != NORMAL or not e.p1:
            continue
        for step in (-1, 1):
            j = i + step
            while 0 <= j < n and evs[j].kind in (SUB, FOUL):
                j += step
            if not 0 <= j < n:
                continue
            b = evs[j]
            if (b.kind == SHOT and b.made and b.p1 == e.p1 and b.sec != e.sec and near(b, e)):
                for k in range(min(i, j), max(i, j) + 1):
                    evs[k].sec = b.sec
                if step == 1:
                    evs.insert(j, evs.pop(i))
                break
    return evs


def _classify_trips(evs: list[Event]) -> None:
    """Mark free throws whose *foul* returns the ball to the shooting team.

    v2 labels flagrant free throws inconsistently before ~2006 and never
    labels away-from-play / inbound / take-foul ones, so look at the fouls
    charged to the other team at the same instant.
    """
    i, n = 0, len(evs)
    while i < n:
        j = i
        while j < n and evs[j].period == evs[i].period and evs[j].sec == evs[i].sec:
            j += 1
        group = evs[i:j]
        fts = [e for e in group if e.kind == FT and e.flavour == NORMAL]
        if fts:
            for team in {e.team for e in fts}:
                fouls = [e for e in group
                         if e.kind == FOUL and e.flavour != TECH and e.team != team]
                if fouls and all(f.flavour == RETAIN for f in fouls):
                    made = [e for e in group if e.kind == SHOT and e.made and e.team == team]
                    for e in fts:
                        if e.team != team:
                            continue
                        # a made basket plus an off-ball foul is an ordinary
                        # and-one unless the foul was flagrant
                        flagrant = any(f.value in _V2_FLAGRANT for f in fouls)
                        if e.ft_of == 1 and made and not flagrant:
                            continue
                        e.flavour = RETAIN
        i = j


def _home_away(sides: dict[int, dict[str, int]]) -> tuple[int, int]:
    teams = sorted(sides, key=lambda t: -sum(sides[t].values()))[:2]
    if len(teams) < 2:
        return 0, 0
    a, b = teams
    lean = {t: sides[t].get("h", 0) - sides[t].get("a", 0) for t in teams}
    return (a, b) if lean[a] >= lean[b] else (b, a)


# -------------------------------------------------------------------- cdn ---

CDN_COLUMNS = [
    "gameId", "orderNumber", "clock", "period", "actionType", "subType",
    "descriptor", "personId", "teamId", "scoreHome", "scoreAway", "shotResult",
    "shotDistance", "assistPersonId", "blockPersonId", "stealPersonId",
    "foulDrawnPersonId", "playerNameI", "description",
]

_ISO_CLOCK = re.compile(r"PT(\d+)M([\d.]+)S")


def parse_cdn(game_id: str, rows: Iterable[tuple]) -> GameEvents:
    """``rows`` are tuples in :data:`CDN_COLUMNS` order."""
    out: list[tuple] = []
    votes: dict[int, dict[int, int]] = {}
    names: dict[int, str] = {}
    lean: dict[int, int] = {}
    prev = (0, 0)
    final = None

    for r in sorted(rows, key=lambda r: _int(r[1])):
        (_, order, clock, period, typ, sub, descr, p1, team, sh, sa, result,
         dist, ast, blk, stl, drawn, name, desc) = r
        period, p1, team = _int(period), _int(p1), _int(team)
        sub, descr, typ = _str(sub), _str(descr), _str(typ)
        m = _ISO_CLOCK.match(_str(clock))
        if not m:
            continue
        sec = int(m.group(1)) * 60 + float(m.group(2))
        if p1 and team:
            v = votes.setdefault(p1, {})
            v[team] = v.get(team, 0) + 1
            if name and p1 not in names:
                names[p1] = _str(name).strip()
        cur = (_int(sh), _int(sa))
        if typ in ("2pt", "3pt", "freethrow", "heave") and _str(result) == "Made" and team:
            # whichever side's score moved is the shooting team's side
            if cur[0] > prev[0] and cur[1] == prev[1]:
                lean[team] = lean.get(team, 0) + 1
            elif cur[1] > prev[1] and cur[0] == prev[0]:
                lean[team] = lean.get(team, 0) - 1
        prev = cur
        final = cur

        ev = None
        if typ in ("2pt", "3pt", "heave"):
            d = _int(dist) if _str(dist) else -1
            ev = Event(period, sec, SHOT, team, p1, _int(ast), _int(blk),
                       value=2 if typ == "2pt" else 3, made=_str(result) == "Made",
                       rim=sub in ("Layup", "DUNK"), dist=d)
        elif typ == "freethrow":
            m = _FT_OF.search(sub)
            n, of = (int(m.group(1)), int(m.group(2))) if m else (1, 1)
            fl = (TECH if descr == "technical"
                  else RETAIN if descr in ("flagrant", "clear-path", "away-from-play",
                                           "transition take", "inbound") else NORMAL)
            ev = Event(period, sec, FT, team, p1, value=1, made=_str(result) == "Made",
                       ft_n=n, ft_of=of, flavour=fl)
        elif typ == "rebound":
            ev = Event(period, sec, REB, team, p1)
        elif typ == "turnover":
            ev = Event(period, sec, TOV, team, p1, _int(stl))
        elif typ == "foul":
            fl = (TECH if sub == "technical"
                  else RETAIN if descr in ("flagrant-type-1", "flagrant-type-2",
                                           "clear-path", "away-from-play",
                                           "transition take", "inbound") else NORMAL)
            ev = Event(period, sec, FOUL, team, p1, _int(drawn), flavour=fl,
                       offensive=sub == "offensive")
        elif typ == "substitution" and p1:
            ev = (Event(period, sec, SUB, team, p1, 0) if sub == "out"
                  else Event(period, sec, SUB, team, 0, p1))
        elif typ == "jumpball":
            ev = Event(period, sec, JUMP, team, 0, 0, p1)
        elif typ == "period":
            ev = (Event(period, 720.0 if period <= 4 else 300.0, START) if sub == "start"
                  else Event(period, 0.0, END))
        if ev is not None:
            out.append(ev)

    teams = sorted({max(v, key=v.get) for v in votes.values()})
    home = away = 0
    if len(teams) == 2:
        a, b = teams
        home, away = (a, b) if lean.get(a, 0) >= lean.get(b, 0) else (b, a)
    # orderNumber is authoritative, but a handful of rows carry a stale one
    idx = sorted(range(len(out)), key=lambda i: (
        out[i].period, -out[i].sec,
        0 if out[i].kind == START else 2 if out[i].kind == END else 1, i))
    evs = [out[i] for i in idx]
    player_team = {p: max(v, key=v.get) for p, v in votes.items()}
    fs = {home: final[0], away: final[1]} if final and home else None
    return GameEvents(game_id, evs, home, away, player_team, names, fs)


# --------------------------------------------------------------------- v3 ---

V3_COLUMNS = [
    "gameId", "actionId", "clock", "period", "actionType", "subType",
    "personId", "teamId", "location", "scoreHome", "scoreAway", "shotResult",
    "shotValue", "shotDistance", "actionNumber", "playerName", "playerNameI",
    "description",
]
_V3_SUB = re.compile(r"SUB:\s*(.+?)\s+FOR\s+(.+)$")
_V3_AST = re.compile(r"\(([^()]+?) \d+ AST\)")


def parse_v3(game_id: str, rows: Iterable[tuple],
             roster: dict[tuple[int, str], list[int]]) -> GameEvents:
    """``roster`` maps (team id, short name as printed) -> player ids, built
    from the whole season so bench players who never touch the ball resolve."""
    out: list[Event] = []
    votes: dict[int, dict[int, int]] = {}
    names: dict[int, str] = {}
    sides: dict[int, dict[str, int]] = {}
    score = None
    last_num, last = None, None
    rows = sorted(rows, key=lambda r: _int(r[1]))
    seen_at: dict[int, list[int]] = {}
    for i, r in enumerate(rows):
        seen_at.setdefault(_int(r[6]), []).append(i)
    on: set[int] = set()  # players who have acted since their last exit

    def who(team, name, at, entering=False):
        ids = roster.get((team, plain_name(name)), [])
        if len(ids) > 1:
            # someone who never appears in this game is not the one
            ids = [p for p in ids if p in seen_at] or ids
            if entering:
                ids = [p for p in ids if p not in on] or ids
            # namesakes: whoever shows up soonest from here on
            ids = sorted(ids, key=lambda p: next(
                (i for i in seen_at.get(p, ()) if i > at), 10 ** 9))
        return ids[0] if ids else 0

    for at, r in enumerate(rows):
        (_, _id, clock, period, typ, sub, p1, team, loc, sh, sa, result, val,
         dist, num, name, _name_i, desc) = r
        period, p1, team, num = _int(period), _int(p1), _int(team), _int(num)
        typ, sub, desc, name = _str(typ), _str(sub), _str(desc), _str(name)
        m = _ISO_CLOCK.match(_str(clock))
        if not m:
            continue
        sec = int(m.group(1)) * 60 + float(m.group(2))
        if _is_team_id(p1):
            p1, team = 0, p1
        if team and loc in ("h", "v"):
            s = sides.setdefault(team, {})
            k = "h" if loc == "h" else "a"
            s[k] = s.get(k, 0) + 1
        if p1 and team:
            v = votes.setdefault(p1, {})
            v[team] = v.get(team, 0) + 1
            names.setdefault(p1, name)
        if _str(sh) and _str(sa):
            cur = (_int(sh), _int(sa))
            if score is None or sum(cur) >= sum(score):
                score = cur
        # steals and blocks are extra rows sharing the parent's action number
        if last is not None and num == last_num and typ == "" and p1:
            if "STEAL" in desc and last.kind == TOV:
                last.p2 = p1
            elif "BLOCK" in desc and last.kind == SHOT:
                last.p3 = p1
            continue
        low = sub.lower()
        ev = None
        if typ in ("Made Shot", "Missed Shot", "Heave"):
            m = _V3_AST.search(desc)
            made = typ == "Made Shot"
            ev = Event(period, sec, SHOT, team, p1,
                       who(team, m.group(1), at) if m and made else 0,
                       value=_int(val) or (3 if typ == "Heave" or "3PT" in desc else 2),
                       made=made, rim=bool(_RIM.search(sub)), dist=_int(dist))
        elif typ == "Free Throw":
            m = _FT_OF.search(sub)
            n, of = (int(m.group(1)), int(m.group(2))) if m else (1, 1)
            fl = (TECH if "technical" in low
                  else RETAIN if "flagrant" in low or "clear path" in low else NORMAL)
            ev = Event(period, sec, FT, team, p1, value=1,
                       made="MISS" not in desc, ft_n=n, ft_of=of, flavour=fl)
        elif typ == "Rebound":
            ev = Event(period, sec, REB, team, p1)
        elif typ == "Turnover" and low != "no turnover":
            ev = Event(period, sec, TOV, team, p1)
        elif typ == "Foul":
            tech = any(w in low for w in ("technical", "3 second", "3-second", "taunting",
                                          "too many", "unsportsmanlike", "delay", "flopping"))
            flag = "flagrant" in low
            ret = flag or any(w in low for w in ("away from play", "clear path",
                                                 "transition take", "inbound"))
            ev = Event(period, sec, FOUL, team, p1, value=14 if flag else 0,
                       flavour=TECH if tech else RETAIN if ret else NORMAL,
                       offensive="offensive" in low)
        elif typ == "Substitution":
            m = _V3_SUB.search(desc)
            pin = who(team, m.group(1), at, entering=True) if m else 0
            on.discard(p1)
            on.add(pin)
            ev = Event(period, sec, SUB, team, p1, pin)
            if pin:
                votes.setdefault(pin, {}).setdefault(team, 1)
        elif typ == "Jump Ball":
            m = re.search(r"Tip to (.+)$", desc)
            tip = plain_name(m.group(1)) if m else ""
            hits = [(t, ids[0]) for (t, nm), ids in roster.items()
                    if nm == tip and t in sides]
            t, p3 = hits[0] if len(hits) == 1 else (0, 0)
            ev = Event(period, sec, JUMP, t, p1, 0, p3)
        elif typ == "period":
            ev = (Event(period, 720.0 if period <= 4 else 300.0, START) if sub == "start"
                  else Event(period, 0.0, END))
            on.clear()
        if ev is not None:
            if p1 and ev.kind in (SHOT, FT, REB, TOV):
                on.add(p1)
            out.append(ev)
            last, last_num = ev, num

    player_team = {p: max(v, key=v.get) for p, v in votes.items() if p}
    home, away = _home_away(sides)
    idx = sorted(range(len(out)), key=lambda i: (
        out[i].period, -out[i].sec,
        0 if out[i].kind == START else 2 if out[i].kind == END else 1, i))
    evs = _repair_order([out[i] for i in idx])
    _classify_trips(evs)
    final = {home: score[0], away: score[1]} if score and home else None
    return GameEvents(game_id, evs, home, away, player_team, names, final)


def plain_name(name: str) -> str:
    """Strip accents: feeds print both 'Jokić' and 'Jokic'."""
    name = unicodedata.normalize("NFKD", _str(name))
    return "".join(c for c in name if not unicodedata.combining(c)).strip().lower()


def v3_roster(rows: Iterable[tuple], full_names: dict[int, str] | None = None,
              ) -> dict[tuple[int, str], list[int]]:
    """(team id, short name) -> player ids, from (id, team, name, name) rows.

    ``full_names`` adds the abbreviations the feed uses for namesakes in
    free text ("Jal. Williams", "St. Curry") but never in its name columns.
    """
    out: dict[tuple[int, str], set[int]] = {}
    members: set[tuple[int, int]] = set()
    for p, team, *printed in rows:
        p, team = _int(p), _int(team)
        if p and team and not _is_team_id(p):
            members.add((team, p))
            for name in printed:
                if _str(name):
                    out.setdefault((team, plain_name(name)), set()).add(p)
    extra: dict[tuple[int, str], set[int]] = {}
    for team, p in members:
        first, _, last = plain_name((full_names or {}).get(p, "")).partition(" ")
        if last:
            keys = {f"{first[:k]}. {last}" for k in range(1, len(first) + 1)} | {first, last}
            for key in keys:
                if (team, key) not in out:
                    extra.setdefault((team, key), set()).add(p)
    return {k: sorted(v) for k, v in {**out, **extra}.items()}
