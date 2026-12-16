"""Validate the two danger-attribution methods with the Version 6 test, at the same pattern end frames.
If a defender's blame is meaningful, the defender who could have cut danger most should be near where the ball goes
next: closer to the ball 2 s after the end frame than his closeness to it now would predict."""
import numpy as np, pandas as pd

def prepare(R):
    """Per-defender rows from scoring.run, with distances to the ball now and 2 s later."""
    D = R.dropna(subset=["player_id"])
    D["d_now"] = np.hypot(D.x - D.ball_x, D.y - D.ball_y)
    D["d_2s"] = np.hypot(D.x - D.b2x, D.y - D.b2y)
    D["window_s"] = (D.move_end - D.move_start) / 10
    return D

def top_hits(D, col, seed=0):
    """Share of actions where the top defender by `col` is among the 3 nearest the ball 2 s later."""
    d = D.dropna(subset=["d_2s", col]).copy()
    d = d[d.groupby("aid")[col].transform("max") > 0] if col.startswith("cut") else d
    d["rk"] = d.groupby("aid").d_2s.rank(method="first")
    top = d.sort_values(col, ascending=False).groupby("aid").head(1)
    return top.rk.le(3).mean(), top.d_2s.median(), top.aid.nunique()

def partial_within(D, col):
    """Per action: rank correlation of `col` with closeness to the ball 2 s later, after removing closeness now."""
    out = []
    for aid, g_ in D.dropna(subset=["d_2s", col]).groupby("aid"):
        if len(g_) < 6 or g_[col].nunique() < 2:
            continue
        r = lambda v: pd.Series(v).rank().to_numpy()
        a, b, c = r(g_[col]), r(-g_.d_2s), r(-g_.d_now)
        ra = a - np.polyval(np.polyfit(c, a, 1), c); rb = b - np.polyval(np.polyfit(c, b, 1), c)
        if ra.std() > 0 and rb.std() > 0:
            out.append((aid, g_.match.iat[0], np.corrcoef(ra, rb)[0, 1]))
    return pd.DataFrame(out, columns=["aid", "match", "rho"])

def ci(P, B=1000, seed=0):
    rng = np.random.default_rng(seed); ms = P.match.unique(); grp = {m: P[P.match == m].rho.to_numpy() for m in ms}
    boot = [np.concatenate([grp[m] for m in rng.choice(ms, len(ms))]).mean() for _ in range(B)]
    return P.rho.mean(), *np.percentile(boot, [2.5, 97.5]), len(P)
