"""Defensive shape change over each action: nearby support and separation around the ball, first frame vs last frame.
One row per action id.

Nearby support  = defending outfield players within NEAR m of the ball.
Separation      = mean distance from each of those nearby defenders to his closest defending outfield teammate.
Groups (from the first frame to the last):
  compact / supported:  support added and separation up by at most 1 m, or support held and separation down by at least 1 m
  stretched / isolated: separation up by at least 1 m and support lost, or up by at least 2 m with support held
  mixed:                every other measured change
"""
import json, numpy as np, pandas as pd

from ..config import DATA as _DATA
DATA = str(_DATA / "matches")
NEAR = 10.0

def defenders_by_team(mid):
    m = json.load(open(f"{DATA}/{mid}/{mid}_match.json"))
    out = {}
    for p in m["players"]:
        if p["player_role"]["acronym"] != "GK":
            out.setdefault(p["team_id"], set()).add(p["id"])
    return out

def measure(frame, team_players):
    """(nearby count, separation) for one tracking frame, or None if the ball isn't located."""
    b = frame["ball_data"]
    if b["x"] is None:
        return None
    pts = np.array([(q["x"], q["y"]) for q in frame["player_data"] if q["player_id"] in team_players and q["x"] is not None])
    if len(pts) < 2:
        return None
    d_ball = np.hypot(pts[:, 0] - b["x"], pts[:, 1] - b["y"])
    near = np.where(d_ball <= NEAR)[0]
    if len(near) == 0:
        return (0, np.nan)
    dd = np.hypot(pts[near, None, 0] - pts[None, :, 0], pts[near, None, 1] - pts[None, :, 1])
    dd[np.arange(len(near)), near] = np.inf
    return (len(near), float(dd.min(axis=1).mean()))

def classify_shape(dn, ds):
    if np.isnan(ds):
        return "unmeasured"
    if (dn > 0 and ds <= 1) or (dn == 0 and ds <= -1):
        return "compact"
    if (ds >= 1 and dn < 0) or (ds >= 2 and dn == 0):
        return "stretched"
    return "mixed"

def run(actions):
    rows = []
    for mid, A in actions.groupby("match"):
        lines = open(f"{DATA}/{mid}/{mid}_tracking_extrapolated.jsonl").read().splitlines()
        teams = defenders_by_team(mid)
        cache = {}
        def at(F, team):
            k = (F, team)
            if k not in cache:
                F = int(F)
                cache[k] = measure(json.loads(lines[F]), teams[team]) if 0 <= F < len(lines) else None
            return cache[k]
        for r in A.itertuples():
            rec = dict(aid=r.aid)
            if pd.notna(r.frame_a) and pd.notna(r.frame_b):
                a, b = at(r.frame_a, r.def_team_id), at(r.frame_b, r.def_team_id)
                if a is not None and b is not None:
                    rec.update(n_a=a[0], n_b=b[0], sep_a=a[1], sep_b=b[1])
                    dn, ds = b[0] - a[0], (b[1] - a[1]) if a[0] and b[0] else np.nan
                    rec.update(d_support=dn, d_sep=ds, shape=classify_shape(dn, ds))
            rows.append(rec)
    S = pd.DataFrame(rows)
    S["shape"] = S["shape"].fillna("unmeasured")
    return S

