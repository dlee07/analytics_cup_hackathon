"""What happens after each action: does the defence win the ball back within 5 s; does the attack shoot within 10 s."""
import numpy as np, pandas as pd
def outcomes(A, e):
    pp = e[e.event_type == "player_possession"].sort_values(["match", "frame_start"])
    out = np.zeros((len(A), 2), bool)
    end = A.frame_b.fillna(A.frame_a).to_numpy()
    for m, idx in A.groupby("match").indices.items():
        g = pp[pp.match == m]; fs = g.frame_start.to_numpy(float); fe = g.frame_end.to_numpy(float); tm = g.team_id.astype(str).to_numpy(); et = g.end_type.to_numpy()
        for i in idx:
            F = end[i]; att = str(A.team_id.iat[i])
            w = (fs > F) & (fs <= F + 50) & (tm != att)
            out[i, 0] = w.any()
            s = (fe >= F) & (fe <= F + 100) & (tm == att) & (et == "shot")
            # stop at the first defensive possession: a shot after a turnover doesn't count
            first_def = fs[(fs > F) & (tm != att)].min(initial=np.inf)
            out[i, 1] = (s & (fe < first_def)).any()
    A = A.copy(); A["regain5"], A["shot10"] = out[:, 0], out[:, 1]
    return A
