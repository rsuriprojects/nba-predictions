"""Download ESPN player box scores for NBA regular seasons into box/{year}.csv.

Usage: python fetch_box.py 2020 2027   (season end years)
"""
import csv, json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "box")
COLS = ["season", "date", "game", "team", "opp", "home", "team_pts", "opp_pts", "player_id", "player",
        "starter", "min", "pts", "fgm", "fga", "tpm", "tpa", "ftm", "fta", "oreb", "dreb", "ast", "stl",
        "blk", "tov", "pf", "pm"]


def get(url, tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=30) as r:
                return json.load(r)
        except Exception:
            time.sleep(2 * (i + 1))
    return None


def events(year):
    d, end, ids = date(year - 1, 10, 1), min(date(year, 4, 20), date.today()), []
    while d <= end:
        j = get(f"{BASE}/scoreboard?dates={d:%Y%m%d}") or {}
        for e in j.get("events", []):
            if e.get("season", {}).get("type") == 2 and e["status"]["type"].get("completed"):
                ids.append(e["id"])
        d += timedelta(days=1)
    return ids


def box(eid, year):
    j = get(f"{BASE}/summary?event={eid}")
    if not j:
        return []
    comp = j["header"]["competitions"][0]
    side = {c["team"]["displayName"]: (c["homeAway"] == "home", int(c.get("score") or 0)) for c in comp["competitors"]}
    if len(side) != 2:
        return []
    when = comp["date"][:10]
    rows = []
    for t in j.get("boxscore", {}).get("players", []):
        team = t["team"]["displayName"]
        opp = next(n for n in side if n != team)
        s = t["statistics"][0]
        keys = s.get("keys", [])
        for a in s.get("athletes", []):
            if a.get("didNotPlay") or not a.get("stats"):
                continue
            v = dict(zip(keys, a["stats"]))
            try:
                mn = float(v.get("minutes") or 0)
                fg, tp, ft = (v[k].split("-") for k in ("fieldGoalsMade-fieldGoalsAttempted",
                              "threePointFieldGoalsMade-threePointFieldGoalsAttempted", "freeThrowsMade-freeThrowsAttempted"))
                rows.append([year, when, eid, team, opp, int(side[team][0]), side[team][1], side[opp][1],
                             a["athlete"]["id"], a["athlete"]["displayName"], int(bool(a.get("starter"))), mn,
                             v["points"], fg[0], fg[1], tp[0], tp[1], ft[0], ft[1], v["offensiveRebounds"],
                             v["defensiveRebounds"], v["assists"], v["steals"], v["blocks"], v["turnovers"],
                             v["fouls"], (v.get("plusMinus") or "0").replace("+", "")])
            except (KeyError, ValueError):
                continue
    return rows


for year in range(int(sys.argv[1]), int(sys.argv[2]) + 1):
    path = f"{OUT}/{year}.csv"
    if os.path.exists(path) and year != date.today().year + (date.today().month >= 8):
        print(year, "already have"); continue
    ids = events(year)
    with ThreadPoolExecutor(8) as ex:
        allrows = [r for rows in ex.map(lambda e: box(e, year), ids) for r in rows]
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(COLS); w.writerows(allrows)
    print(year, len(ids), "games", len(allrows), "player rows", flush=True)
