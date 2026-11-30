"""Player ratings, from ESPN box scores, turned into team strength for one game.

Each player has two running per-minute ratings from his past games: Game Score
(a box-score summary of everything he did) and plus-minus. Older games count
less (each game multiplies the past by DECAY), players with few minutes are
pulled toward average (PRIOR_MIN minutes of an average player), and at a new
season everything is multiplied by CARRY. A player keeps his rating when he is
traded, so roster changes show up right away.

A team's strength for a game is its available players' ratings times their
usual minutes, scaled to 240 minutes. Available = anyone who played for the
team in its last 10 games, minus players ruled out on ESPN's injury report.

Backtested on 2023-24 to 2026-27 (3,995 games): 68.6% with player ratings vs
67.3% without, log loss 0.593 vs 0.605. See research/player_test.py.

The state is saved in players/state.json and updated each morning with the
previous days' box scores (about one ESPN call per game, no key needed).
"""
import json
import os
from datetime import date, timedelta

from nba_source import BR_NAMES, ESPN_ALIAS, _get_json as _get_strict


def _get_json(url):
    try:
        return _get_strict(url)
    except Exception as e:
        print(f"  ESPN fetch failed: {url.split('?')[0].rsplit('/', 1)[-1]}: {e}")
        return None

ESPN = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
STATE = "players/state.json"
DECAY, PRIOR_MIN, CARRY = 0.99, 100, 0.5
LG_GS = 0.3653          # league Game Score per minute, 2015-16 to 2026-27
KEYS = ["minutes", "points", "fieldGoalsMade-fieldGoalsAttempted",
        "threePointFieldGoalsMade-threePointFieldGoalsAttempted",
        "freeThrowsMade-freeThrowsAttempted", "offensiveRebounds", "defensiveRebounds",
        "assists", "steals", "blocks", "turnovers", "fouls", "plusMinus"]


def team_name(espn_name):
    n = ESPN_ALIAS.get(espn_name, espn_name)
    return n if n in BR_NAMES else None


def game_score(pts, fgm, fga, ftm, fta, oreb, dreb, ast, stl, blk, tov, pf):
    return (pts + .4 * fgm - .7 * fga - .4 * (fta - ftm) + .7 * oreb + .3 * dreb
            + stl + .7 * ast + .7 * blk - .4 * pf - tov)


def parse_box(summary):
    """[(team, player_id, name, minutes, game score, plus-minus)] from an ESPN summary."""
    out = []
    for t in summary.get("boxscore", {}).get("players", []):
        team = team_name(t["team"]["displayName"])
        if not team:
            continue
        s = t["statistics"][0]
        keys = s.get("keys", [])
        for a in s.get("athletes", []):
            if a.get("didNotPlay") or not a.get("stats"):
                continue
            v = dict(zip(keys, a["stats"]))
            try:
                mn = float(v["minutes"] or 0)
                fgm, fga = map(float, v["fieldGoalsMade-fieldGoalsAttempted"].split("-"))
                ftm, fta = map(float, v["freeThrowsMade-freeThrowsAttempted"].split("-"))
                gs = game_score(float(v["points"]), fgm, fga, ftm, fta, float(v["offensiveRebounds"]),
                                float(v["defensiveRebounds"]), float(v["assists"]), float(v["steals"]),
                                float(v["blocks"]), float(v["turnovers"]), float(v["fouls"]))
                pm = float((v.get("plusMinus") or "0").replace("+", ""))
            except (KeyError, ValueError):
                continue
            if mn > 0:
                out.append((team, str(a["athlete"]["id"]), a["athlete"]["displayName"], mn, gs, pm))
    return out


def empty_state():
    return {"season": None, "last_date": None, "done": [], "gs": {}, "pm": {}, "min": {},
            "usual": {}, "recent": {}, "names": {}}


def load():
    if os.path.exists(STATE):
        with open(STATE) as f:
            return json.load(f)
    return empty_state()


def save(st):
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    st["done"] = st["done"][-400:]
    with open(STATE, "w") as f:
        json.dump(st, f, separators=(",", ":"))


def new_season(st, season):
    if st["season"] is not None and season != st["season"]:
        for k in ("gs", "pm", "min"):
            st[k] = {p: v * CARRY for p, v in st[k].items()}
    st["season"] = season


def add_game(st, rows):
    """Update ratings with one finished game's player rows (from parse_box)."""
    teams = {}
    for team, pid, name, mn, gs, pm in rows:
        st["gs"][pid] = DECAY * st["gs"].get(pid, 0) + gs
        st["pm"][pid] = DECAY * st["pm"].get(pid, 0) + pm
        st["min"][pid] = DECAY * st["min"].get(pid, 0) + mn
        key = f"{pid}|{team}"
        st["usual"][key] = 0.8 * st["usual"][key] + 0.2 * mn if key in st["usual"] else mn
        st["names"][pid] = name
        teams.setdefault(team, []).append(pid)
    for team, pids in teams.items():
        st["recent"][team] = (st["recent"].get(team, []) + [pids])[-10:]


def rating(st, pid, stat):
    lg = LG_GS if stat == "gs" else 0.0
    return (st[stat].get(pid, 0) + lg * PRIOR_MIN) / (st["min"].get(pid, 0) + PRIOR_MIN)


def strength(st, team, out_ids=()):
    """{"gs": .., "pm": ..} for `team`, without players in `out_ids`."""
    pool = {p for g in st["recent"].get(team, []) for p in g} - set(out_ids)
    mins = {p: st["usual"].get(f"{p}|{team}", 0.0) for p in pool}
    total = sum(mins.values())
    if not total:
        return {"gs": 0.0, "pm": 0.0}
    res = {}
    for stat, lg in (("gs", LG_GS), ("pm", 0.0)):
        res[stat] = sum(rating(st, p, stat) * m * 240 / total for p, m in mins.items()) - lg * 240
    return res


def value(st, team, pid):
    """How much a player matters to his team: usual minutes x Game Score rating."""
    return st["usual"].get(f"{pid}|{team}", 0.0) * (rating(st, pid, "gs") - LG_GS + 0.1)


def update(st, season, yesterday):
    """Add every finished regular-season game up to `yesterday` not added yet."""
    start = date.fromisoformat(st["last_date"]) - timedelta(days=2) if st["last_date"] else yesterday
    done, added, d = set(st["done"]), 0, start
    while d <= yesterday:
        board = _get_json(f"{ESPN}/scoreboard?dates={d:%Y%m%d}")
        if board is None:
            print(f"  stopping at {d}; will retry next run")
            return st

        for e in sorted(board.get("events", []), key=lambda e: e.get("date", "")):
            if (e["id"] in done or e.get("season", {}).get("type") != 2
                    or not e["status"]["type"].get("completed")):
                continue
            summary = _get_json(f"{ESPN}/summary?event={e['id']}")
            if summary is None:
                print(f"  stopping at {d}; will retry next run")
                return st
            rows = parse_box(summary)
            if len({r[0] for r in rows}) != 2:
                continue
            new_season(st, season)
            add_game(st, rows)
            st["done"].append(e["id"]); done.add(e["id"]); added += 1
        st["last_date"] = str(d)
        d += timedelta(days=1)
    print(f"  player ratings: added {added} games through {yesterday}")
    return st
