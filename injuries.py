"""Players ruled out today, from ESPN's injury report.

Only "Out" and suspended players count; day-to-day players usually play.
players.py leaves them out of their team's strength for today's games.

Until Nov 29, 2026 this file instead lowered a team's Elo by a VORP-based
cost per missing player. Player ratings replaced that: they handle missing
players directly and were backtested (old injury reports aren't kept, so the
Elo cost never could be).
"""
import re

from nba_source import BR_NAMES, ESPN_ALIAS, _get_json

INJURY_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
OUT = {"Out", "Suspension"}


def out_today():
    """{team: [(ESPN athlete id, name)]} for players ruled out. {} on any failure."""
    try:
        report = _get_json(INJURY_URL).get("injuries", [])
    except Exception as e:
        print(f"  injuries skipped: {e}")
        return {}
    out = {}
    for team in report:
        name = ESPN_ALIAS.get(team.get("displayName"), team.get("displayName"))
        if name not in BR_NAMES:
            continue
        for inj in team.get("injuries", []):
            if inj.get("status") not in OUT:
                continue
            a = inj.get("athlete", {})
            pid = str(a.get("id") or "")
            if not pid:
                for link in a.get("links", []):
                    m = re.search(r"/id/(\d+)", link.get("href", ""))
                    if m:
                        pid = m.group(1)
                        break
            out.setdefault(name, []).append((pid, a.get("displayName", "")))
    print(f"  injuries: {sum(map(len, out.values()))} players out across {len(out)} teams")
    return out
