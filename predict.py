"""Daily NBA game predictions. Runs standalone, no notebook state."""
import json, os, time
from datetime import datetime, timezone, timedelta
import pandas as pd, numpy as np

from nba_source import fetch_preseason
from odds import favorites_for
from rosters import roster_z
from injuries import out_today
import players

SEASON = int(os.environ.get("SEASON", 2027))
TEST_DATE = os.environ.get("TEST_DATE")
MONTHS = ["october","november","december","january","february","march","april"]
BASE, K, HCA, CARRY = 1500, 15, 65, 0.5
ROSTER_W = 60          # Elo points per standard deviation of roster strength

def fetch_season(year):
    frames = []
    for m in MONTHS:
        url = f"https://www.basketball-reference.com/leagues/NBA_{year}_games-{m}.html"
        try:
            frames.append(pd.read_html(url)[0])
        except Exception:
            pass
        time.sleep(3)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={"Visitor/Neutral":"away","PTS":"away_pts",
                            "Home/Neutral":"home","PTS.1":"home_pts"})
    df = df[df["Date"] != "Date"]
    df["date"] = pd.to_datetime(df["Date"], format="%a, %b %d, %Y", errors="coerce")
    # A schedule with no results yet may not have PTS columns at all.
    # Create them as empty so the rest of the code has something to work with.
    for col in ("away_pts", "home_pts"):
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # Tip-off in US Eastern, e.g. "7:30p", so a late run never picks a game
    # that has already started.
    if "Start (ET)" in df.columns:
        t = df["Start (ET)"].astype(str).str.strip().str.replace(r"([ap])$", r"\1m", regex=True)
        df["tip"] = pd.to_datetime(df["Date"] + " " + t, format="%a, %b %d, %Y %I:%M%p", errors="coerce")
    return df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

def update_elo(r, played):
    for g in played.itertuples():
        rh, ra = r.get(g.home, BASE), r.get(g.away, BASE)
        exp = 1/(1+10**(-((rh+HCA)-ra)/400))
        act = 1.0 if g.home_pts > g.away_pts else 0.0
        # Bigger wins move ratings more (538's NBA margin multiplier), damped
        # when the stronger team wins big. Backtested on 2023-24 to 2026-27:
        # 67.1% vs 66.7% without it.
        win_gap = (rh+HCA-ra) if act else (ra-rh-HCA)
        mult = (abs(g.home_pts - g.away_pts) + 3)**0.8 / (7.5 + 0.006*win_gap)
        r[g.home] = rh + K*mult*(act-exp)
        r[g.away] = ra - K*mult*(act-exp)
    return r

def rest_days(played, today):
    last = {}
    for g in played.itertuples():
        last[g.home] = g.date
        last[g.away] = g.date
    return {t: min((today - d).days, 7) for t, d in last.items()}

def games_on(sched, today):
    """Rows of sched happening on `today`. Safe on an empty table."""
    if len(sched) == 0:
        return sched
    return sched[sched["date"] == today]

# Features: Elo gap, home rest, away rest, home b2b, away b2b, then the
# player-rating gaps (Game Score, plus-minus) from players.py. Fit on 2016-17
# to 2025-26 by research/fit_players.py: 68.7% on held-out 2023-24 to 2026-27
# vs 67.2% for the same model without players.
W  = np.array([0.1705, -0.0153, 0.0197, -0.1295, 0.1054, 0.3378, 0.4532])
MU = np.array([0.0579, 2.1953, 2.1007, 0.2139, 0.2606, 0.1389, -0.0893])
SD = np.array([121.3698, 1.0517, 1.0351, 0.4101, 0.439, 9.7524, 27.0853])
B  = 0.2867

# Elo only, for when player ratings aren't available (a backfilled day, where
# today's ratings would leak results, or a missing state file).
# Fit on 2014-15 to 2022-23.
W0  = np.array([0.8038, 0.0318, 0.0122, -0.0479, 0.1212])
MU0 = np.array([0.0, 2.2, 2.05, 0.13, 0.23])
SD0 = np.array([124.11, 0.91, 0.92, 0.34, 0.42])
B0  = 0.3365

# Preseason: last season's ratings say much less (stars rest, rosters changed).
# Backtested on the 2022-23 to 2025-26 preseasons (263 games), counting the
# Elo gap at half strength gave the best-calibrated probabilities; accuracy
# was ~53% whatever we did. When ESPN posts a betting line, that is used instead.
PRESEASON_SHRINK = 0.5

def win_prob(elo, rest, home, away, shrink=1.0, gap=None):
    """`gap` is (Game Score gap, plus-minus gap) from players.py, or None."""
    rh, ra = elo.get(home, BASE), elo.get(away, BASE)
    hr = rest.get(home, 3); ar = rest.get(away, 3)
    x = np.array([(rh-ra)*shrink, hr, ar, int(hr<=1), int(ar<=1)])
    if gap is None:
        z = np.dot((x-MU0)/SD0, W0) + B0
    else:
        x = np.append(x, np.array(gap) * shrink)
        z = np.dot((x-MU)/SD, W) + B
    return rh, ra, float(1/(1+np.exp(-z)))

def player_gap(st, home, away, out=None):
    """(Game Score gap, plus-minus gap), home minus away, without `out` players."""
    if not st:
        return None
    out = out or {}
    h = players.strength(st, home, [p for p, _ in out.get(home, [])])
    a = players.strength(st, away, [p for p, _ in out.get(away, [])])
    return (h["gs"] - a["gs"], h["pm"] - a["pm"])

def game_prob(elo, rest, g, season_type, gap=None):
    """(home elo, away elo, p_home, source) for one scheduled game."""
    src = "elo" if gap is None else "players"
    if season_type == "preseason":
        market = getattr(g, "p_market", np.nan)
        rh, ra, p = win_prob(elo, rest, g.home, g.away, PRESEASON_SHRINK, gap)
        if pd.notna(market):
            return rh, ra, float(market), "market"
        return rh, ra, p, src
    rh, ra, p = win_prob(elo, rest, g.home, g.away, gap=gap)
    return rh, ra, p, src

def key_outs(st, team, out):
    """Names of today's out players who usually play for `team`, biggest loss first."""
    if not st:
        return [n for _, n in out.get(team, [])]
    hurt = [(players.value(st, team, p), n) for p, n in out.get(team, [])
            if st["usual"].get(f"{p}|{team}", 0) >= 10]
    return [n for _, n in sorted(hurt, reverse=True)]

def state_before(base_elo, sched, day):
    """Elo and rest days using ONLY regular-season results from before `day`.

    Preseason outcomes never move Elo: starters play ~15 minutes, and letting
    them in would corrupt the regular-season record this project exists to keep.
    """
    played = sched.dropna(subset=["home_pts","away_pts"]) if len(sched) else sched
    if len(played):
        played = played[played["date"] < day]
    return update_elo(dict(base_elo), played), rest_days(played, day)

# Picks wait for the day's injury news, most of which comes out by late
# morning: a run before LOCK_HOUR (Eastern) logs nothing, unless a game tips
# within EARLY_TIP_HOURS and might otherwise be missed (GitHub often starts
# runs hours late, so the next run may not come in time).
LOCK_HOUR, EARLY_TIP_HOURS = 11, 3

def predict_day(base_elo, sched, pre, day, backfilled=False, inj=None, now=None, st=None):
    """Picks for `day`. `st` is today's player state (None: Elo only), `inj`
    today's out_today(); `now` (Eastern) skips games that have already tipped off."""
    elo, rest = state_before(base_elo, sched, day)
    out, held = [], 0
    for slate, season_type in ((games_on(sched, day), "regular"),
                               (games_on(pre, day), "preseason")):
        for g in slate.itertuples():
            if now is not None and pd.notna(getattr(g, "tip", pd.NaT)) and g.tip <= now:
                print(f"  skipped {g.away} @ {g.home}: already started")
                continue
            if now is not None and now < day + pd.Timedelta(hours=LOCK_HOUR):
                tip = getattr(g, "tip", pd.NaT)
                if pd.isna(tip) or tip > now + pd.Timedelta(hours=EARLY_TIP_HOURS):
                    held += 1
                    continue
            outs = inj if (inj and season_type == "regular") else {}
            rh, ra, p, source = game_prob(elo, rest, g, season_type,
                                          player_gap(st, g.home, g.away, outs))
            _, _, p_plain, _ = game_prob(elo, rest, g, season_type, player_gap(st, g.home, g.away))
            row = {
                "logged_at_utc": datetime.now(timezone.utc).isoformat(),
                "game_date": str(day.date()),
                "season_type": season_type,
                "away": g.away, "home": g.home,
                "home_elo": round(rh,1), "away_elo": round(ra,1),
                "p_home": round(p,4),
                "pick": g.home if p > 0.5 else g.away,
                "source": source,
            }
            if inj is not None and season_type == "regular":
                # What the pick would have been without injuries, to check
                # whether they help (score.py compares the two).
                row["p_home_no_inj"] = round(p_plain, 4)
                for side, t in (("home", g.home), ("away", g.away)):
                    names = key_outs(st, t, outs)
                    if names:
                        row[f"out_{side}"] = names
            if backfilled:
                # Logged after the game, but computed only from data that
                # existed before it. Flagged so the site can say so.
                row["backfilled"] = True
            out.append(row)
    if held:
        print(f"  holding {held} picks until {LOCK_HOUR}:00 ET, after the morning injury news")
    return out

def add_favorites(rows, odds):
    """Put the betting favorite next to the model's pick, where there is a line."""
    for r in rows:
        o = odds.get((r["home"], r["away"]))
        if o and o["fav"]:
            r["fav"] = o["fav"]
            r["fav_ml"] = o["fav_ml"]
            r["fav_prob"] = o["fav_prob"]
    n = sum("fav" in r for r in rows)
    print(f"betting favorite found for {n} of {len(rows)} games")

def write_day(rows, day):
    os.makedirs("predictions", exist_ok=True)
    path = f"predictions/{day.date()}.json"
    with open(path, "w") as f:
        json.dump(rows, f, indent=2)
    return path

def write_upcoming(base_elo, sched, pre, today, st=None):
    """Every scheduled game from today on, with a projected pick.

    Projections use today's ratings for every future game and are rebuilt each
    run, so they sharpen as the season goes. Rest days come from the schedule
    itself, which is fixed in advance.
    """
    elo, _ = state_before(base_elo, sched, today)
    games = []
    for df, season_type in ((sched, "regular"), (pre, "preseason")):
        if not len(df):
            continue
        for g in df[df["date"] >= today].itertuples():
            prior = sched[(sched["date"] < g.date)] if len(sched) else sched
            rest = rest_days(prior, g.date)
            rh, ra, p, source = game_prob(elo, rest, g, season_type, player_gap(st, g.home, g.away))
            games.append({
                "game_date": str(g.date.date()),
                "season_type": season_type,
                "away": g.away, "home": g.home,
                "home_elo": round(rh,1), "away_elo": round(ra,1),
                "p_home": round(p,4),
                "pick": g.home if p > 0.5 else g.away,
                "source": source,
            })
    games.sort(key=lambda r: (r["game_date"], r["home"]))
    with open("upcoming.json", "w") as f:
        json.dump({"generated_at_utc": datetime.now(timezone.utc).isoformat(),
                   "today": str(today.date()),
                   "elo": {t: round(v,1) for t, v in sorted(elo.items(), key=lambda kv: -kv[1])},
                   "games": games}, f, indent=1)
    print(f"wrote {len(games)} upcoming games to upcoming.json")

def main():
    # Both branches must produce a timezone-NAIVE timestamp, because the dates
    # scraped from Basketball Reference are naive and pandas refuses to compare
    # naive against aware.
    if TEST_DATE:
        today = pd.Timestamp(TEST_DATE).normalize()
    else:
        et_now = datetime.now(timezone.utc) - timedelta(hours=5)   # shift to US Eastern
        today = pd.Timestamp(et_now).tz_localize(None).normalize()  # drop the UTC label

    # --- starting ratings: from this season's rosters ---
    # If the player stats can't be fetched, fall back to carrying over part of
    # last season's Elo.
    z = roster_z(SEASON)
    if z:
        elo = {t: BASE + ROSTER_W*v for t, v in z.items()}
        print(f"rated {len(elo)} rosters for {SEASON}")
    else:
        prev = fetch_season(SEASON - 1)
        elo = {}
        if len(prev):
            elo = update_elo({}, prev.dropna(subset=["home_pts","away_pts"]))
            elo = {t: BASE + CARRY*(v - BASE) for t, v in elo.items()}
            print(f"no roster data; carried {len(elo)} ratings from {SEASON-1}")
        else:
            print(f"no {SEASON-1} data; starting everyone at {BASE}")

    # Regular season comes from Basketball Reference; preseason from ESPN,
    # because Basketball Reference does not publish preseason games.
    sched = fetch_season(SEASON)
    pre   = fetch_preseason(SEASON)
    print(f"{len(sched)} regular-season games scheduled, {len(pre)} preseason")

    # Fill in any earlier game day that has no predictions file (a missed run,
    # or the start of the season before the pipeline was working).
    days = set()
    for df in (sched, pre):
        if len(df):
            days |= set(df.loc[df["date"] < today, "date"])
    for day in sorted(days):
        if os.path.exists(f"predictions/{day.date()}.json"):
            continue
        rows = predict_day(elo, sched, pre, day, backfilled=True)
        if rows:
            print(f"backfilled {len(rows)} predictions for {day.date()}")
            write_day(rows, day)

    # Player ratings and injuries only exist for real mornings, like the odds:
    # the saved player state is as of last night, so it would leak results
    # into a TEST_DATE.
    inj, now_et, st = None, None, None
    if not TEST_DATE:
        now_et = pd.Timestamp(datetime.now(timezone.utc) - timedelta(hours=5)).tz_localize(None)
        st = players.load()
        if st["last_date"]:
            st = players.update(st, SEASON, (today - pd.Timedelta(days=1)).date())
            players.save(st)
        else:
            print("  no player state; using Elo only")
            st = None
        inj = out_today()
    rows = predict_day(elo, sched, pre, today, inj=inj, now=now_et, st=st)
    # The job runs several times a day, because GitHub often starts it hours
    # late and a source can briefly miss games. Picks already logged today
    # are never changed; a later run only adds games that are missing.
    path = f"predictions/{today.date()}.json"
    logged = json.load(open(path)) if os.path.exists(path) and not TEST_DATE else []
    have = {(r["home"], r["away"]) for r in logged}
    rows = [r for r in rows if (r["home"], r["away"]) not in have]
    # The favorite baseline only exists for real mornings: there are no
    # pregame odds for a TEST_DATE or a backfilled day.
    if rows and not TEST_DATE:
        add_favorites(rows, favorites_for(today))
    if rows:
        path = write_day(logged + rows, today)
        print(f"wrote {len(rows)} new predictions to {path} ({len(logged)} already logged)")
        for r in rows:
            tag = "" if r["season_type"] == "regular" else " [preseason]"
            fav = f" (fav {r['fav']} {r['fav_prob']:.0%})" if "fav" in r else ""
            hurt = "".join(f" (out {', '.join(r['out_'+s][:3])})" for s in ("away", "home") if "out_"+s in r)
            print(f"  {r['away']} @ {r['home']}: {r['p_home']:.1%} -> {r['pick']}{fav}{tag}{hurt}")
    elif logged:
        print(f"all {len(logged)} games on {today.date()} already logged")
    else:
        print(f"no new picks for {today.date()}")

    write_upcoming(elo, sched, pre, today, st)

if __name__ == "__main__":
    main()
