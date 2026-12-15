"""Grade past predictions against actual results.

Regular season and preseason are graded into the same results.csv but kept
apart by the `season_type` column, and reported as two separate records.
"""
import json, glob, time, os
import pandas as pd

from nba_source import BR_NAMES, ESPN_ALIAS, _get_json, fetch_preseason

SEASON = int(os.environ.get("SEASON", 2027))
MONTHS = ["october","november","december","january","february","march","april"]

def fetch(year):
    frames = []
    for m in MONTHS:
        try:
            frames.append(pd.read_html(
                f"https://www.basketball-reference.com/leagues/NBA_{year}_games-{m}.html")[0])
        except Exception:
            pass
        time.sleep(3)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True).rename(columns={
        "Visitor/Neutral":"away","PTS":"away_pts","Home/Neutral":"home","PTS.1":"home_pts"})
    df = df[df["Date"] != "Date"]
    df["date"] = pd.to_datetime(df["Date"], format="%a, %b %d, %Y", errors="coerce")
    for col in ("away_pts", "home_pts"):
        if col not in df.columns:
            df[col] = pd.NA
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["date","home_pts","away_pts"])

# Finished games from both sources.
res = fetch(SEASON)
pre = fetch_preseason(SEASON)
if len(pre):
    pre = pre.dropna(subset=["home_pts","away_pts"])

if len(res) == 0 and len(pre) == 0:
    print("no finished games yet")
    raise SystemExit

# One lookup table, with each game remembering which kind it was.
actual = {}
for df, season_type in ((res, "regular"), (pre, "preseason")):
    for r in df.itertuples():
        actual[(str(r.date.date()), r.home, r.away)] = {
            "home_pts": int(r.home_pts),
            "away_pts": int(r.away_pts),
            "winner": r.home if r.home_pts > r.away_pts else r.away,
            "season_type": season_type,
        }

# Basketball Reference can take hours to post last night's scores, and the
# scheduled runs often land before it does. ESPN has finals right away, so any
# logged regular-season game still missing is looked up there.
def espn_finals(day):
    """{(date, home, away): result} for finished regular-season games on `day`."""
    try:
        data = _get_json("https://site.api.espn.com/apis/site/v2/sports/basketball/nba/"
                         f"scoreboard?dates={day.replace('-', '')}")
    except Exception as e:
        print(f"  ESPN finals for {day} failed: {e}")
        return {}
    out = {}
    for e in data.get("events", []):
        if e.get("season", {}).get("type") != 2 or not e["status"]["type"].get("completed"):
            continue
        side = {}
        for c in e["competitions"][0]["competitors"]:
            name = ESPN_ALIAS.get(c["team"]["displayName"], c["team"]["displayName"])
            side[c["homeAway"]] = (name, int(c["score"]))
        (h, hp), (a, ap) = side["home"], side["away"]
        if h in BR_NAMES and a in BR_NAMES:
            out[(day, h, a)] = {"home_pts": hp, "away_pts": ap, "winner": h if hp > ap else a,
                                "season_type": "regular"}
    return out

missing = set()
for f in sorted(glob.glob("predictions/*.json")):
    for p in json.load(open(f)):
        if p.get("season_type", "regular") == "regular" and (p["game_date"], p["home"], p["away"]) not in actual:
            missing.add(p["game_date"])
today_et = str((pd.Timestamp.utcnow() - pd.Timedelta(hours=5)).date())
for day in sorted(d for d in missing if d <= today_et):
    found = espn_finals(day)
    if found:
        print(f"  {len(found)} finals for {day} from ESPN")
    for k, v in found.items():
        actual.setdefault(k, v)

rows = []
for f in sorted(glob.glob("predictions/*.json")):
    for p in json.load(open(f)):
        a = actual.get((p["game_date"], p["home"], p["away"]))
        if not a:
            continue
        rows.append({
            "game_date": p["game_date"],
            # Predictions logged before preseason existed have no tag; they are
            # all regular season.
            "season_type": p.get("season_type", a["season_type"]),
            "away": p["away"], "home": p["home"],
            "pick": p["pick"],
            "p_home": p["p_home"],
            "conf": round(max(p["p_home"], 1 - p["p_home"]), 4),
            "away_pts": a["away_pts"], "home_pts": a["home_pts"],
            "margin": a["home_pts"] - a["away_pts"],
            "winner": a["winner"],
            "correct": p["pick"] == a["winner"],
            "backfilled": bool(p.get("backfilled", False)),
            # Betting-favorite baseline. Blank for games logged without odds.
            "fav": p.get("fav", ""),
            "fav_prob": p.get("fav_prob", ""),
            "fav_correct": (p["fav"] == a["winner"]) if p.get("fav") else "",
            # The same pick without injuries, for checking whether they help.
            "p_home_no_inj": p.get("p_home_no_inj", ""),
        })

if not rows:
    print("no graded games yet")
    raise SystemExit

d = pd.DataFrame(rows).sort_values(["game_date", "home"])

def report(sub, label):
    if not len(sub):
        return
    print(f"=== {label} ===")
    print(f"{sub['correct'].sum()} / {len(sub)} = {sub['correct'].mean():.1%}")
    bins = pd.cut(sub["conf"], [0.5,0.6,0.7,1.0])
    print(sub.groupby(bins, observed=True)["correct"].agg(["mean","count"]).round(3))
    print()

report(d[d["season_type"] == "regular"], "REGULAR SEASON (the record)")
report(d[d["season_type"] == "preseason"], "PRESEASON (logged separately)")

# Model vs favorite, on the games where both made a pick.
both = d[d["fav"] != ""]
if len(both):
    fav_ok = both["fav_correct"] == True
    split = both[both["pick"] != both["fav"]]
    print("=== MODEL vs FAVORITE ===")
    print(f"model    {both['correct'].sum()} / {len(both)} = {both['correct'].mean():.1%}")
    print(f"favorite {fav_ok.sum()} / {len(both)} = {fav_ok.mean():.1%}")
    print(f"disagreed on {len(split)}: model won {split['correct'].sum()}, "
          f"favorite won {(split['fav_correct'] == True).sum()}")
    print()

# With vs without injuries, on games where injuries were checked.
inj = d[d["p_home_no_inj"] != ""]
if len(inj):
    home_won = inj["winner"] == inj["home"]
    plain_ok = (inj["p_home_no_inj"].astype(float) > 0.5) == home_won
    changed = inj[(inj["p_home"] > 0.5) != (inj["p_home_no_inj"].astype(float) > 0.5)]
    print("=== WITH vs WITHOUT INJURIES ===")
    print(f"with     {inj['correct'].sum()} / {len(inj)} = {inj['correct'].mean():.1%}")
    print(f"without  {plain_ok.sum()} / {len(inj)} = {plain_ok.mean():.1%}")
    print(f"injuries flipped {len(changed)} picks: {changed['correct'].sum()} of them right")
    print()

d.to_csv("results.csv", index=False)
print("wrote results.csv")
