"""Backtest player-based team ratings on top of the live-style Elo model.

Each player gets a running per-minute rating from his past games only (decayed,
shrunk toward average for players with few minutes, carried across seasons).
Before each game, a team's strength = sum of its players' ratings x their usual
minutes, scaled to 240 minutes. Two player stats are tried: Game Score (box
score) and plus-minus.

Who plays: "known" uses the players who actually played (like a perfect injury
report); "unknown" uses whoever played for the team in its last 5 games (no
injury info at all). The live site would sit between the two.

Train 2017-2021, choose settings on 2022-2023, test on 2024-2027.
"""
import itertools
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

DIR = sys.argv[1] if len(sys.argv) > 1 else "box"
YEARS = range(2016, 2028)
BASE, K, HCA, CARRY = 1500, 15, 65, 0.5


def load():
    b = pd.concat([pd.read_csv(f"{DIR}/{y}.csv") for y in YEARS], ignore_index=True)
    b["date"] = pd.to_datetime(b["date"])
    b = b[b["min"] > 0]
    b["gs"] = (b.pts + .4 * b.fgm - .7 * b.fga - .4 * (b.fta - b.ftm) + .7 * b.oreb + .3 * b.dreb
               + b.stl + .7 * b.ast + .7 * b.blk - .4 * b.pf - b.tov)
    return b.sort_values(["date", "game"], kind="stable")


def build(b, decay, m0, carry_p):
    """One row per game with Elo, rest, and player features (pre-game only)."""
    lg = {"gs": (b.gs.sum() / b["min"].sum()), "pm": 0.0}
    S = {s: defaultdict(float) for s in ("gs", "pm")}       # decayed value sums
    M = defaultdict(float)                                  # decayed minutes
    usual = defaultdict(float)                              # (player, team) -> usual minutes
    recent = defaultdict(list)                              # team -> last 5 games' player lists
    elo, last, season = {}, {}, None
    rows = []
    for (gid,), g in b.groupby(["game"], sort=False):
        yr = g.season.iat[0]
        if yr != season:                                    # new season: carry over
            if season is not None:
                elo = {t: BASE + CARRY * (v - BASE) for t, v in elo.items()}
                for s in S:
                    for p in S[s]:
                        S[s][p] *= carry_p
                for p in M:
                    M[p] *= carry_p
            season, last = yr, {}
        teams = g.groupby("team")
        if len(teams) != 2:
            continue
        info = {}
        for t, tg in teams:
            h = int(tg.home.iat[0])
            pts, opp = tg.team_pts.iat[0], tg.opp_pts.iat[0]
            feats = {}
            pool = {p for gl in recent[t] for p in gl}
            for mode, plist in (("known", list(tg.player_id)),
                                ("unknown", sorted({p for gl in recent[t][-5:] for p in gl})),
                                ("live", [p for p in tg.player_id if p in pool])):
                mins = np.array([usual.get((p, t), 0.0) for p in plist])
                if mins.sum() <= 0:
                    mins = np.ones(len(plist))
                mins = mins * 240 / mins.sum()
                for s in S:
                    r = np.array([(S[s][p] + lg[s] * m0) / (M[p] + m0) for p in plist])
                    feats[f"{s}_{mode}"] = float((r * mins).sum() - lg[s] * 240)
            rest = min((tg.date.iat[0] - last[t]).days, 7) if t in last else 3
            info[t] = dict(home=h, pts=pts, opp=opp, rest=rest, b2b=int(rest <= 1), **feats)
        (ht, hi), (at, ai) = sorted(info.items(), key=lambda kv: -kv[1]["home"])
        if hi["home"] != 1:
            continue
        rh, ra = elo.get(ht, BASE), elo.get(at, BASE)
        row = dict(season=season, y=int(hi["pts"] > hi["opp"]), elo=rh - ra,
                   h_rest=hi["rest"], a_rest=ai["rest"], h_b2b=hi["b2b"], a_b2b=ai["b2b"])
        for k in hi:
            if k.startswith(("gs_", "pm_")):
                row[k] = hi[k] - ai[k]
        rows.append(row)
        # ---- updates after the game
        act = 1.0 if hi["pts"] > hi["opp"] else 0.0
        exp = 1 / (1 + 10 ** (-((rh + HCA) - ra) / 400))
        wgap = (rh + HCA - ra) if act else (ra - rh - HCA)
        mult = (abs(hi["pts"] - hi["opp"]) + 3) ** 0.8 / (7.5 + 0.006 * wgap)
        elo[ht], elo[at] = rh + K * mult * (act - exp), ra - K * mult * (act - exp)
        for t, tg in teams:
            last[t] = tg.date.iat[0]
            recent[t] = (recent[t] + [list(tg.player_id)])[-10:]
            for p, mn, gs, pm in zip(tg.player_id, tg["min"], tg.gs, tg.pm):
                S["gs"][p] = decay * S["gs"][p] + gs
                S["pm"][p] = decay * S["pm"][p] + pm
                M[p] = decay * M[p] + mn
                usual[(p, t)] = 0.8 * usual[(p, t)] + 0.2 * mn if (p, t) in usual else mn
    return pd.DataFrame(rows)


BASEF = ["elo", "h_rest", "a_rest", "h_b2b", "a_b2b"]


def score(df, feats, fit_on, test_on):
    tr, te = df[df.season.isin(fit_on)], df[df.season.isin(test_on)]
    mu, sd = tr[feats].mean(), tr[feats].std()
    m = LogisticRegression(C=1e3, max_iter=3000).fit((tr[feats] - mu) / sd, tr.y)
    p = np.clip(m.predict_proba((te[feats] - mu) / sd)[:, 1], 1e-6, 1 - 1e-6)
    y = te.y.values
    return np.mean((p > .5) == y), -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)), len(te)


if __name__ == "__main__":
    b = load()
    print(len(b), "player rows", b.game.nunique(), "games", flush=True)
    TRAIN, VAL, TEST = range(2017, 2022), [2022, 2023], range(2024, 2028)
    variants = {"current model": BASEF,
                "+ box (known)": BASEF + ["gs_known"], "+ +/- (known)": BASEF + ["pm_known"],
                "+ both (known)": BASEF + ["gs_known", "pm_known"],
                "+ both (unknown)": BASEF + ["gs_unknown", "pm_unknown"]}
    variants["+ both (live-like)"] = BASEF + ["gs_live", "pm_live"]
    best = None
    for decay, m0, cp in [(0.99, 100, 0.5)]:
        df = build(b, decay, m0, cp)
        a, l, _ = score(df, BASEF + ["gs_known", "pm_known"], TRAIN, VAL)
        print(f"decay {decay} m0 {m0} carry {cp}: val {a:.1%} ll {l:.4f}", flush=True)
        if best is None or l < best[0]:
            best = (l, (decay, m0, cp), df)
    print("chosen", best[1])
    df = best[2]
    for name, f in variants.items():
        a, l, n = score(df, f, list(TRAIN) + VAL, TEST)
        a7, l7, n7 = score(df, f, list(TRAIN) + VAL, [2027])
        print(f"{name:<18} test {a:.1%} ll {l:.4f} (n={n})   2026-27 {a7:.1%} ll {l7:.4f} (n={n7})")
