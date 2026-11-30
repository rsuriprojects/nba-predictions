"""Replay all box scores through nba-predictions/players.py (the live code),
collect pregame features, check the backtest, fit the live weights, and save
the player state as of the last downloaded game.

Usage (from research/, after fetch_box.py 2016 2027): python fit_players.py
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, "..")
import players as P  # noqa: E402

BASE, K, HCA, CARRY = 1500, 15, 65, 0.5
b = pd.concat([pd.read_csv(f"box/{y}.csv", dtype={"player_id": str, "game": str}) for y in range(2016, 2028)])
b["team"] = b.team.map(P.team_name)
b = b[b.team.notna() & (b["min"] > 0)]
b["gs"] = P.game_score(b.pts, b.fgm, b.fga, b.ftm, b.fta, b.oreb, b.dreb, b.ast, b.stl, b.blk, b.tov, b.pf)
b["date"] = pd.to_datetime(b.date)
b = b.sort_values(["date", "game"], kind="stable")

st, elo, last, rows = P.empty_state(), {}, {}, []
for gid, g in b.groupby("game", sort=False):
    if g.team.nunique() != 2:
        continue
    season = int(g.season.iat[0])
    if season != st["season"]:
        if st["season"] is not None:
            elo = {t: BASE + CARRY * (v - BASE) for t, v in elo.items()}
            last = {}
        P.new_season(st, season)
    h = g[g.home == 1]; a = g[g.home == 0]
    ht, at = h.team.iat[0], a.team.iat[0]
    hp, ap = h.team_pts.iat[0], h.opp_pts.iat[0]
    day = g.date.iat[0]
    feat = {}
    for side, t, tg in (("h", ht, h), ("a", at, a)):
        pool = {p for gl in st["recent"].get(t, []) for p in gl}
        feat[side] = P.strength(st, t, out_ids=pool - set(tg.player_id))   # live-like
        feat[side + "_rest"] = min((day - last[t]).days, 7) if t in last else 3
    rh, ra = elo.get(ht, BASE), elo.get(at, BASE)
    rows.append(dict(season=season, y=int(hp > ap), elo=rh - ra, h_rest=feat["h_rest"], a_rest=feat["a_rest"],
                     h_b2b=int(feat["h_rest"] <= 1), a_b2b=int(feat["a_rest"] <= 1),
                     gs=feat["h"]["gs"] - feat["a"]["gs"], pm=feat["h"]["pm"] - feat["a"]["pm"]))
    act = 1.0 if hp > ap else 0.0
    exp = 1 / (1 + 10 ** (-((rh + HCA) - ra) / 400))
    wgap = (rh + HCA - ra) if act else (ra - rh - HCA)
    m = (abs(hp - ap) + 3) ** 0.8 / (7.5 + 0.006 * wgap)
    elo[ht], elo[at] = rh + K * m * (act - exp), ra - K * m * (act - exp)
    last[ht] = last[at] = day
    P.add_game(st, list(zip(g.team, g.player_id, g.player, g["min"], g.gs, g.pm)))
    if season == 2027:
        st["done"].append(gid)

df = pd.DataFrame(rows)
F0 = ["elo", "h_rest", "a_rest", "h_b2b", "a_b2b"]
F = F0 + ["gs", "pm"]


def fit(tr, feats):
    mu, sd = tr[feats].mean(), tr[feats].std()
    return LogisticRegression(C=1e3, max_iter=3000).fit((tr[feats] - mu) / sd, tr.y), mu, sd


def test(feats, train, tst):
    m, mu, sd = fit(df[df.season.isin(train)], feats)
    te = df[df.season.isin(tst)]
    p = np.clip(m.predict_proba((te[feats] - mu) / sd)[:, 1], 1e-6, 1 - 1e-6)
    return f"{np.mean((p > .5) == te.y):.1%} ll {-np.mean(te.y*np.log(p)+(1-te.y)*np.log(1-p)):.4f} n={len(te)}"


for name, f in (("without players", F0), ("with players", F)):
    print(f"{name:<16} test 2024-27: {test(f, range(2017, 2024), range(2024, 2028))}"
          f"   2026-27: {test(f, range(2017, 2024), [2027])}")

m, mu, sd = fit(df[df.season.between(2017, 2026)], F)
print("W  =", np.round(m.coef_[0], 4).tolist())
print("MU =", np.round(mu.values, 4).tolist())
print("SD =", np.round(sd.values, 4).tolist())
print("B  =", round(float(m.intercept_[0]), 4))
st["last_date"] = "2026-11-28"
P.STATE = "../players/state.json"
P.save(st)
print("saved state:", len(st["min"]), "players")
