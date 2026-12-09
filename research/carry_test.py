"""Does last season count too much in the player ratings?

Same ratings as players.py, but the season-to-season carry can differ for
Game Score and plus-minus (each with its own minutes, so the shrinkage stays
consistent). Weights are fit on 2016-17 to 2025-26; judged on this season
(2026-27, every game so far) and, as a check, on 2023-24 to 2025-26 with
weights fit on 2016-17 to 2022-23.

Usage: venv/bin/python carry_test.py CARRY_GS CARRY_PM
"""
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, "../nba-predictions")
import players as P  # noqa: E402

CG, CP = float(sys.argv[1]), float(sys.argv[2])
BASE, K, HCA, CARRY = 1500, 15, 65, 0.5
b = pd.concat([pd.read_csv(f"box/{y}.csv", dtype={"player_id": str, "game": str}) for y in range(2016, 2028)])
b["team"] = b.team.map(P.team_name)
b = b[b.team.notna() & (b["min"] > 0)]
b["gs"] = P.game_score(b.pts, b.fgm, b.fga, b.ftm, b.fta, b.oreb, b.dreb, b.ast, b.stl, b.blk, b.tov, b.pf)
b["date"] = pd.to_datetime(b.date)
b = b.sort_values(["date", "game"], kind="stable")

S = {"gs": defaultdict(float), "pm": defaultdict(float)}
M = {"gs": defaultdict(float), "pm": defaultdict(float)}
LG = {"gs": P.LG_GS, "pm": 0.0}
usual, recent = {}, defaultdict(list)


def strength(team, plist):
    mins = {p: usual.get((p, team), 0.0) for p in plist}
    tot = sum(mins.values())
    if not tot:
        return {"gs": 0.0, "pm": 0.0}
    return {s: sum((S[s][p] + LG[s] * P.PRIOR_MIN) / (M[s][p] + P.PRIOR_MIN) * m * 240 / tot
                   for p, m in mins.items()) - LG[s] * 240 for s in S}


elo, last, season, rows = {}, {}, None, []
for gid, g in b.groupby("game", sort=False):
    if g.team.nunique() != 2:
        continue
    yr = int(g.season.iat[0])
    if yr != season:
        if season is not None:
            elo = {t: BASE + CARRY * (v - BASE) for t, v in elo.items()}
            last = {}
            for s, c in (("gs", CG), ("pm", CP)):
                for p in S[s]:
                    S[s][p] *= c; M[s][p] *= c
        season = yr
    h, a = g[g.home == 1], g[g.home == 0]
    ht, at = h.team.iat[0], a.team.iat[0]
    hp, ap, day = h.team_pts.iat[0], h.opp_pts.iat[0], g.date.iat[0]
    f = {}
    for side, t, tg in (("h", ht, h), ("a", at, a)):
        pool = {p for gl in recent[t] for p in gl}
        f[side] = strength(t, [p for p in tg.player_id if p in pool])      # live-like
        f[side + "r"] = min((day - last[t]).days, 7) if t in last else 3
    rh, ra = elo.get(ht, BASE), elo.get(at, BASE)
    rows.append(dict(season=season, y=int(hp > ap), elo=rh - ra, hr=f["hr"], ar=f["ar"],
                     hb=int(f["hr"] <= 1), ab=int(f["ar"] <= 1),
                     gs=f["h"]["gs"] - f["a"]["gs"], pm=f["h"]["pm"] - f["a"]["pm"]))
    act = 1.0 if hp > ap else 0.0
    exp = 1 / (1 + 10 ** (-((rh + HCA) - ra) / 400))
    wgap = (rh + HCA - ra) if act else (ra - rh - HCA)
    mult = (abs(hp - ap) + 3) ** 0.8 / (7.5 + 0.006 * wgap)
    elo[ht], elo[at] = rh + K * mult * (act - exp), ra - K * mult * (act - exp)
    last[ht] = last[at] = day
    for t, tg in g.groupby("team"):
        recent[t] = (recent[t] + [list(tg.player_id)])[-10:]
        for p, mn, gs, pm in zip(tg.player_id, tg["min"], tg.gs, tg.pm):
            for s, v in (("gs", gs), ("pm", pm)):
                S[s][p] = P.DECAY * S[s][p] + v
                M[s][p] = P.DECAY * M[s][p] + mn
            usual[(p, t)] = 0.8 * usual[(p, t)] + 0.2 * mn if (p, t) in usual else mn

df = pd.DataFrame(rows)
F = ["elo", "hr", "ar", "hb", "ab", "gs", "pm"]


def ev(train, test):
    tr, te = df[df.season.isin(train)], df[df.season.isin(test)]
    mu, sd = tr[F].mean(), tr[F].std()
    m = LogisticRegression(C=1e3, max_iter=3000).fit((tr[F] - mu) / sd, tr.y)
    p = np.clip(m.predict_proba((te[F] - mu) / sd)[:, 1], 1e-6, 1 - 1e-6)
    y = te.y.values
    return np.mean((p > .5) == y), -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)), len(te)


a1, l1, n1 = ev(range(2017, 2027), [2027])
a2, l2, n2 = ev(range(2017, 2024), range(2024, 2027))
print(f"carry gs {CG:<4} pm {CP:<4} | this season {a1:.1%} ll {l1:.4f} (n={n1}) | 2023-26 check {a2:.1%} ll {l2:.4f} (n={n2})", flush=True)
