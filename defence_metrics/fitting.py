"""Fitting the model: pitch-control settings, the context value regression and the carry model.

Ported from defensive_shape_fitting.ipynb. `run(refit=False)` extracts the frames the model needs, builds the pass,
possession-start and carry datasets, and either re-fits every setting (refit=True, about an hour) or loads the fitted
values from models/ and only re-scores them on the held-out matches. Either way it returns the held-out results.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from .config import CACHE, DATA, MODELS, TEST_MATCHES, all_matches

DERIVED = CACHE / "frames"; DERIVED.mkdir(parents=True, exist_ok=True)
FITTED = MODELS
TEST = TEST_MATCHES
NMAX = 24


def needed_frames(m):
    e = pd.read_csv(DATA / f"matches/{m}/{m}_dynamic_events.csv", low_memory=False, usecols=["event_type", "frame_start", "frame_end"])
    pp = e[e.event_type == "player_possession"]
    return {x + d for col in ("frame_start", "frame_end") for x in pp[col].dropna().astype(int) for d in (-2, 0, 2)}

def extract(m):
    out = DERIVED / f"{m}.parquet"
    if out.exists():
        return "cached"
    raw = DATA / f"matches/{m}/{m}_tracking_extrapolated.jsonl"; downloaded = False
    assert raw.exists() and raw.stat().st_size > 10_000, f"{raw} is missing or a Git LFS pointer: run `git lfs pull`"
    need, rows = needed_frames(m), []
    with open(raw) as fh:
        for i, line in enumerate(fh):
            if i in need:
                r = json.loads(line)
                rows += [(r["frame"], p["player_id"], p["x"], p["y"], p["is_detected"]) for p in r["player_data"]]
                if r["ball_data"].get("x") is not None:
                    rows.append((r["frame"], -1, r["ball_data"]["x"], r["ball_data"]["y"], True))
    pd.DataFrame(rows, columns=["frame", "player_id", "x", "y", "is_detected"]).to_parquet(out, index=False)
    if downloaded:
        raw.unlink()
    return f"{len(need)} frames"



PHYS_AGG = pd.read_csv(DATA / "aggregates" / "aus1league_physicalaggregates_20242025.csv") \
    .groupby("player_id")[["psv99", "timetosprint_top3"]].mean()

def load(m):
    meta = json.load(open(DATA / "matches" / m / f"{m}_match.json"))
    ev = pd.read_csv(DATA / "matches" / m / f"{m}_dynamic_events.csv", low_memory=False)
    pl = pd.DataFrame([{"player_id": p["id"], "team_id": p["team_id"], "gk": p["player_role"]["name"] == "Goalkeeper",
                        "group": p["player_role"]["position_group"]} for p in meta["players"]]).join(PHYS_AGG, on="player_id")
    for c in ["psv99", "timetosprint_top3"]:
        pl[c] = pl[c].fillna(pl.groupby("group")[c].transform("median")).fillna(PHYS_AGG[c].median())
    pl["vmax"] = pl.psv99 / 3.6; pl["amax"] = np.clip((25 / 3.6) / pl.timetosprint_top3, 3.0, 7.0)
    frames = {f: g.set_index("player_id") for f, g in pd.read_parquet(DERIVED / f"{m}.parquet").groupby("frame")}
    return ev, pl.set_index("player_id"), frames

def state(frames, pl, frame, att_team, att_side):
    """Same as frame_state in the main notebook."""
    if frame not in frames:
        return None
    flip = -1.0 if att_side == "right_to_left" else 1.0
    cur = frames[frame]; prv = frames.get(frame - 2, cur); nxt = frames.get(frame + 2, cur)
    ball = cur.loc[-1, ["x", "y"]].to_numpy(float) * flip if -1 in cur.index else None
    p = cur.drop(index=-1, errors="ignore"); p = p[p.index.isin(pl.index)]
    xy = p[["x", "y"]].to_numpy(float) * flip
    a = prv.reindex(p.index)[["x", "y"]].to_numpy(float) * flip; c = nxt.reindex(p.index)[["x", "y"]].to_numpy(float) * flip
    a = np.where(np.isnan(a), xy, a); c = np.where(np.isnan(c), xy, c)
    info = pl.loc[p.index]
    return {"pid": p.index.to_numpy(), "xy": xy, "v": (c - a) / 0.4, "att": (info.team_id == att_team).to_numpy(),
            "gk": info.gk.to_numpy(), "vmax": info.vmax.to_numpy(), "amax": info.amax.to_numpy(), "ball": ball}

def pad(s):
    n = min(len(s["pid"]), NMAX)
    out = {"xy": np.zeros((NMAX, 2)), "v": np.zeros((NMAX, 2)), "vmax": np.ones(NMAX), "amax": np.ones(NMAX),
           "att": np.zeros(NMAX, bool), "gk": np.zeros(NMAX, bool), "valid": np.zeros(NMAX, bool)}
    for k in ("xy", "v", "vmax", "amax", "att", "gk"):
        out[k][:n] = s[k][:n]
    out["valid"][:n] = True
    return out



def build_datasets(matches):
    """Passes with a targeted option (at release) and possession starts (with SkillCorner EPV), as in the fitting notebook."""
    P, S = [], []
    for m in matches:
        ev, pl, frames = load(m)
        po = ev[ev.event_type == "passing_option"]; runs = ev[ev.event_type == "off_ball_run"].set_index("event_id")
        tgt = po[po.targeted == True].drop_duplicates("associated_player_possession_event_id").set_index("associated_player_possession_event_id")
        for e in ev[ev.event_type == "player_possession"].sort_values("frame_start").itertuples():
            s0 = state(frames, pl, int(e.frame_start), e.team_id, e.attacking_side)
            if s0 is not None and s0["att"].sum() >= 7 and (~s0["att"]).sum() >= 7 and pd.notna(e.possession_epv_for_start):
                S.append({"m": m, **pad(s0), "c": np.array([e.x_start, e.y_start], float), "epv": e.possession_epv_for_start})
            if e.end_type != "pass" or e.event_id not in tgt.index:
                continue
            s = state(frames, pl, int(e.frame_end), e.team_id, e.attacking_side)
            if s is None or s["ball"] is None or s["att"].sum() < 7 or (~s["att"]).sum() < 7:
                continue
            o = tgt.loc[e.event_id]; r = np.where(s["pid"] == o.player_id)[0]
            if not len(r) or r[0] >= NMAX:
                continue
            r = r[0]; run_id = o.associated_off_ball_run_event_id
            method, end, t_left = 0, s["xy"][r], 0.0
            if pd.notna(run_id) and run_id in runs.index and runs.loc[run_id].frame_end > e.frame_end:
                method, end, t_left = 2, np.array([runs.loc[run_id].x_end, runs.loc[run_id].y_end], float), (runs.loc[run_id].frame_end - e.frame_end) / 10
            elif np.linalg.norm(s["v"][r]) > 2.0:
                method = 1
            P.append({"m": m, **pad(s), "ball": s["ball"], "r_idx": r, "r_xy": s["xy"][r], "r_v": s["v"][r], "r_method": method,
                      "r_run_end": end, "r_t_left": t_left, "completed": e.pass_outcome == "successful", "sc_xpass": o.xpass_completion})
    stack = lambda rows: {k: np.array([r[k] for r in rows]) for k in rows[0]}
    return stack(P), stack(S)


NAMES = ["T_REACT", "OMEGA", "V_BALL", "SIGMA", "TIE_BREAK", "V_LOFT", "T_HANG", "LOFT_CONTROL", "RUN_CREDIT", "ACC_SCALE"]
DEFAULTS = dict(T_REACT=0.5, OMEGA=2 * np.pi, V_BALL=15.0, SIGMA=0.45, TIE_BREAK=0.3, V_LOFT=12.0, T_HANG=0.6,
                LOFT_CONTROL=0.8, RUN_CREDIT=1.0, ACC_SCALE=1.0)
BOUNDS = [(0.1, 1.2), (np.pi / 2, 4 * np.pi), (10, 25), (0.15, 1.2), (0.0, 1.0), (8, 20), (0.2, 1.5), (0.4, 1.0), (0.0, 1.0), (0.5, 1.5)]
sig = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))

def facing_proxy(xy, v, ball):
    return np.where(np.linalg.norm(v, axis=2, keepdims=True) > 1.5, v, ball[:, None, :] - xy)

def time_to_reach_b(xy, v, vmax, amax, facing, targets, th):
    a = amax * th["ACC_SCALE"]; p_r = xy + v * th["T_REACT"]
    diff = targets[:, None, :, :] - p_r[:, :, None, :]; d = np.linalg.norm(diff, axis=3)
    vm, am = vmax[:, :, None], a[:, :, None]; d_acc = vm ** 2 / (2 * am)
    t = th["T_REACT"] + np.where(d < d_acc, np.sqrt(2 * d / am), vm / am + (d - d_acc) / vm)
    f = facing / (np.linalg.norm(facing, axis=2, keepdims=True) + 1e-9); u = diff / (d[..., None] + 1e-9)
    return t + np.where(d > 1.0, np.arccos(np.clip((u * f[:, :, None, :]).sum(3), -1, 1)) / th["OMEGA"], 0.0)

def project(D, th):
    p, v, ball, method, end, t_left = D["r_xy"], D["r_v"], D["ball"], D["r_method"], D["r_run_end"], np.maximum(D["r_t_left"], 0.1)
    def pos(t):
        run = p + (end - p) * np.minimum(1.0, t / t_left)[:, None]; vel = p + v * np.minimum(t, 2.0)[:, None]
        return np.where((method == 2)[:, None], run, np.where((method == 1)[:, None], vel, p))
    t = np.linalg.norm(p - ball, axis=1) / th["V_BALL"]
    for _ in range(8):
        t = np.linalg.norm(pos(t) - ball, axis=1) / th["V_BALL"]
    return pos(t), np.where(method > 0, t, np.nan)

def p_succ_b(D, th, target=None, use_receiver=True):
    k = np.pi / (np.sqrt(3) * th["SIGMA"])
    if target is None:
        target, t_arr = project(D, th)
    else:
        t_arr = np.full(len(target), np.nan)
    ball, xy, v, valid, att = D["ball"], D["xy"], D["v"], D["valid"], D["att"]
    fr = np.linspace(0.15, 0.9, 8)
    path = ball[:, None, :] + fr[None, :, None] * (target[:, None, :] - ball[:, None, :])
    T = time_to_reach_b(xy, v, D["vmax"], D["amax"], facing_proxy(xy, v, ball), np.concatenate([target[:, None], path], 1), th)
    T = np.where(valid[:, :, None], T, np.inf)
    if use_receiver:
        r, i = D["r_idx"], np.arange(len(D["r_idx"]))
        rt = t_arr + (1 - th["RUN_CREDIT"]) * np.maximum(0, T[i, r, 0] - np.nan_to_num(t_arr))
        T[i, r, 0] = np.where(np.isnan(t_arr), T[i, r, 0], np.minimum(T[i, r, 0], rt))
    Tt = T[:, :, 0]
    t_att = np.where(att, Tt, np.inf).min(1); t_def = np.where(~att & valid, Tt, np.inf).min(1)
    d_ball = np.linalg.norm(target - ball, axis=1); tb = d_ball / th["V_BALL"]
    eff = lambda t, b: np.maximum(t, b) + th["TIE_BREAK"] * t
    p_att = sig(k * (eff(t_def, tb) - eff(t_att, tb)))
    Tp = np.where((~att & valid)[:, :, None], T[:, :, 1:], np.inf).min(1)
    d_path = np.linalg.norm(path - ball[:, None, :], axis=2)
    p_int = (sig(k * (d_path / th["V_BALL"] - Tp)) * (d_path > 2.0)).max(1)
    tl = d_ball / th["V_LOFT"] + th["T_HANG"]
    p_loft = np.where(d_ball > 15.0, th["LOFT_CONTROL"] * sig(k * (eff(t_def, tl) - eff(t_att, tl))), 0.0)
    return np.maximum((1 - p_int) * p_att, p_loft)



def fit_settings(TR, y_tr):
    """Maximise the likelihood of real pass outcomes (Powell, two starts). About an hour."""
    def nll(x):
        p = np.clip(p_succ_b(TR, dict(zip(NAMES, x))), 1e-4, 1 - 1e-4)
        return -np.mean(y_tr * np.log(p) + (1 - y_tr) * np.log(1 - p))
    x0 = np.array([DEFAULTS[n] for n in NAMES]); best = None
    for start in [x0, x0 * np.array([1.2, 1, 1.1, 1.3, 0.5, 1, 1, 1, 0.6, 1])]:
        start = np.clip(start, [b[0] for b in BOUNDS], [b[1] for b in BOUNDS])
        r = minimize(nll, start, method="Powell", bounds=BOUNDS, options={"maxiter": 40, "xtol": 1e-3, "ftol": 1e-5})
        best = r if best is None or r.fun < best.fun else best
    return dict(zip(NAMES, map(float, best.x)))

def pass_scores(D, yv, th):
    p = np.clip(p_succ_b(D, th), 1e-4, 1 - 1e-4)
    return {"AUC": roc_auc_score(yv, p), "log-loss": log_loss(yv, p), "Brier": brier_score_loss(yv, p)}, p

def calibration(p, y, bins=np.linspace(0, 1, 6)):
    idx = np.clip(np.digitize(p, bins) - 1, 0, len(bins) - 2)
    return pd.DataFrame({"pred": p, "actual": y, "b": idx}).groupby("b").agg(pred=("pred", "mean"), actual=("actual", "mean"), n=("actual", "size"))


HALF_L, HALF_W = 52.5, 34.0
GRID_X = np.arange(-HALF_L + 0.5, HALF_L, 1.0); GRID_Y = np.arange(-HALF_W + 0.5, HALF_W, 1.0)
GX, GY = np.meshgrid(GRID_X, GRID_Y)

def value_surface(x, y_, epv, bin_m=3.0, smooth=2.5, k=5.0):
    xb = np.arange(-HALF_L, HALF_L + bin_m, bin_m); yb = np.arange(-HALF_W, HALF_W + bin_m, bin_m)
    s, _, _ = np.histogram2d(x, y_, [xb, yb], weights=epv); n, _, _ = np.histogram2d(x, y_, [xb, yb])
    m = gaussian_filter((s + k * np.median(epv)) / (n + k), smooth, mode="nearest")
    f = RegularGridInterpolator(((xb[:-1] + xb[1:]) / 2, (yb[:-1] + yb[1:]) / 2), m, bounds_error=False, fill_value=None)
    return f(np.column_stack([GX.ravel(), GY.ravel()])).reshape(GX.shape)

def lookup(grid, xy):
    ix = np.clip(np.round(xy[..., 0] + HALF_L - 0.5).astype(int), 0, len(GRID_X) - 1)
    iy = np.clip(np.round(xy[..., 1] + HALF_W - 0.5).astype(int), 0, len(GRID_Y) - 1)
    return grid[iy, ix]

def features(D, c, th):
    xy, v, valid, att = D["xy"], D["v"], D["valid"], D["att"]; defn = ~att & valid
    T = time_to_reach_b(xy, v, D["vmax"], D["amax"], facing_proxy(xy, v, c), c[:, None, :], th)[:, :, 0]
    pressure = np.clip(np.where(defn, T, np.inf).min(1), 0, 4)
    nearest = np.clip(np.where(defn, np.linalg.norm(xy - c[:, None], axis=2), np.inf).min(1), 0, 20)
    goal = np.array([HALF_L, 0.0]); to_goal = goal - c; to_def = xy - c[:, None, :]
    cosang = (to_def * to_goal[:, None]).sum(2) / (np.linalg.norm(to_def, axis=2) * np.linalg.norm(to_goal, axis=1)[:, None] + 1e-9)
    closer = np.linalg.norm(xy - goal, axis=2) < np.linalg.norm(to_goal, axis=1)[:, None]
    ahead = (defn & (cosang > np.cos(np.radians(30))) & closer).sum(1)
    return np.column_stack([pressure, np.log1p(nearest), ahead])



def fit_value(STARTS, FIT):
    """Regress log EPV at possession starts on location value plus pitch-control features (training matches),
    and report held-out R² and rank correlation for location only, the model, and a gradient-boosting ceiling."""
    c = STARTS["c"]; F = features(STARTS, c, FIT); epv = STARTS["epv"].astype(float)
    ok_ = (epv > 0) & np.isfinite(F).all(1); s_test = np.isin(STARTS["m"], TEST)
    tr, te = ok_ & ~s_test, ok_ & s_test
    V_loc = value_surface(c[tr, 0], c[tr, 1], epv[tr]); base = lookup(V_loc, c)
    close = np.exp(-np.linalg.norm(np.array([HALF_L, 0]) - c, axis=1) / 25.0)
    X = np.column_stack([F, F * close[:, None]])
    FEAT = ["pressure_time", "log1p_nearest_def_m", "defenders_ahead",
            "pressure_time×near_goal", "log1p_nearest_def_m×near_goal", "defenders_ahead×near_goal"]
    beta, *_ = np.linalg.lstsq(np.column_stack([np.ones(tr.sum()), X[tr]]), np.log(epv[tr]) - np.log(base[tr]), rcond=None)
    pred_ctx = base * np.exp(np.column_stack([np.ones(len(X)), X]) @ beta)
    gbm = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(np.column_stack([c, F])[tr], np.log(epv[tr]))
    pred_gbm = np.exp(gbm.predict(np.column_stack([c, F])))
    r2 = lambda p, msk: 1 - ((np.log(epv[msk]) - np.log(p[msk])) ** 2).sum() / ((np.log(epv[msk]) - np.log(epv[msk]).mean()) ** 2).sum()
    res = pd.DataFrame([{"model": lab, "held-out R² (log EPV)": r2(p, te), "held-out Spearman ρ": spearmanr(p[te], epv[te]).statistic}
                        for lab, p in [("location only", base), ("location + pitch-control features", pred_ctx),
                                       ("gradient boosting (ceiling)", pred_gbm)]])
    model = {"grid_x0": float(GRID_X[0]), "grid_y0": float(GRID_Y[0]), "V_loc": V_loc.round(6).tolist(),
             "intercept": float(beta[0]), "coef": dict(zip(FEAT, map(float, beta[1:]))), "near_goal_scale_m": 25.0,
             "cone_deg": 30.0, "nearest_cap_m": 20.0, "pressure_cap_s": 4.0, "results": res.to_dict("records"),
             "n_train": int(tr.sum()), "n_test": int(te.sum()), "test_matches": TEST}
    return model, res



CARRY_STEP = 2                                     # frames between moments: 0.2 s

def carry_events(ev):
    return ev[(ev.event_type == "player_possession") & (ev.carry == True) & (ev.distance_covered >= 3.0)
              & ev.end_type.isin(["pass", "shot", "foul_suffered", "possession_loss"])]

def extract_carries(m):
    """Every 2nd frame inside each carry (±2 for velocities), the same way as `extract` in Section 1."""
    out = DERIVED / f"{m}_carries.parquet"
    if out.exists():
        return "cached"
    ev = pd.read_csv(DATA / f"matches/{m}/{m}_dynamic_events.csv", low_memory=False)
    c = carry_events(ev)
    need = {f + d for a, b in zip(c.frame_start.astype(int), c.frame_end.astype(int)) for f in range(a, b + 1, CARRY_STEP) for d in (-2, 0, 2)}
    raw = DATA / f"matches/{m}/{m}_tracking_extrapolated.jsonl"; downloaded = False
    assert raw.exists() and raw.stat().st_size > 10_000, f"{raw} is missing or a Git LFS pointer: run `git lfs pull`"
    rows = []
    with open(raw) as fh:
        for i, line in enumerate(fh):
            if i in need:
                r = json.loads(line)
                rows += [(r["frame"], p["player_id"], p["x"], p["y"], p["is_detected"]) for p in r["player_data"]]
                if r["ball_data"].get("x") is not None:
                    rows.append((r["frame"], -1, r["ball_data"]["x"], r["ball_data"]["y"], True))
    pd.DataFrame(rows, columns=["frame", "player_id", "x", "y", "is_detected"]).to_parquet(out, index=False)
    if downloaded:
        raw.unlink()
    return f"{len(need)} frames"



def carry_moments(matches):
    rows = []
    for m in matches:
        extract_carries(m)
        ev, pl, frames = load(m)
        frames.update({f: g.set_index("player_id") for f, g in pd.read_parquet(DERIVED / f"{m}_carries.parquet").groupby("frame")})
        for e in carry_events(ev).itertuples():
            lost = e.end_type == "possession_loss"; fs = list(range(int(e.frame_start), int(e.frame_end) + 1, CARRY_STEP))
            for j, f in enumerate(fs):
                s = state(frames, pl, f, e.team_id, e.attacking_side)
                if s is None:
                    continue
                r = np.where(s["pid"] == e.player_id)[0]
                if not len(r) or r[0] >= NMAX or s["att"].sum() < 7 or (~s["att"]).sum() < 7:
                    continue
                rows.append({"m": m, "carry": f"{m}_{e.event_id}", **pad(s), "c_idx": r[0], "p": s["xy"][r[0]], "pv": s["v"][r[0]],
                             "event": bool(lost and j == len(fs) - 1), "is_start": j == 0, "kept": not lost,
                             "pressure0": e.overall_pressure_start_id if pd.notna(e.overall_pressure_start_id) else 0.0,
                             "dist": e.distance_covered, "vmax_c": pl.loc[e.player_id, "vmax"]})
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}

H_NAMES = ["BASE", "RATE", "MARGIN", "SIGMA"]
H_BOUNDS = [(1e-4, 2.0), (0.0, 10.0), (-1.0, 2.0), (0.1, 2.0)]

def hazard(hth, td):
    return hth["BASE"] + hth["RATE"] * sig(np.pi / (np.sqrt(3) * hth["SIGMA"]) * (hth["MARGIN"] - td)).sum(-1)

def fit_carry(MOMENTS, FIT, refit):
    """Survival model for keeping the ball during a carry; held-out AUC on real carries vs SkillCorner-pressure baselines."""
    m_test = np.isin(MOMENTS["m"], TEST)
    Tm = time_to_reach_b(MOMENTS["xy"], MOMENTS["v"], MOMENTS["vmax"], MOMENTS["amax"],
                         facing_proxy(MOMENTS["xy"], MOMENTS["v"], MOMENTS["p"]), MOMENTS["p"][:, None, :], FIT)[:, :, 0]
    TD = np.where(~MOMENTS["att"] & MOMENTS["valid"], Tm, np.inf); evt, DT = MOMENTS["event"].astype(float), CARRY_STEP / 10
    old = json.load(open(FITTED / "carry_model.json"))
    if refit:
        def h_nll(x):
            p = np.clip(1 - np.exp(-hazard(dict(zip(H_NAMES, x)), TD[~m_test]) * DT), 1e-7, 1 - 1e-7)
            return -np.mean(evt[~m_test] * np.log(p) + (1 - evt[~m_test]) * np.log(1 - p))
        best = None
        for start_ in [[0.05, 0.5, 0.3, 0.4], [0.02, 2.0, 0.0, 0.8], [0.1, 0.2, 0.8, 0.3]]:
            r_ = minimize(h_nll, start_, method="Powell", bounds=H_BOUNDS, options={"maxiter": 80, "xtol": 1e-4, "ftol": 1e-7})
            best = r_ if best is None or r_.fun < best.fun else best
        H_FIT = dict(zip(H_NAMES, map(float, best.x)))
    else:
        H_FIT = old["hazard"]
    cr = pd.DataFrame({"carry": MOMENTS["carry"], "m": MOMENTS["m"], "h": hazard(H_FIT, TD) * DT, "kept": MOMENTS["kept"],
                       "p0": MOMENTS["pressure0"], "dist": MOMENTS["dist"]}).groupby("carry").agg(
        m=("m", "first"), h=("h", "sum"), kept=("kept", "first"), p0=("p0", "first"), dist=("dist", "first"))
    cr["p_keep"] = np.exp(-cr.h); ct = cr.m.isin(TEST); yk = cr.kept.astype(float)
    oh = lambda s: np.eye(6)[s.astype(int).to_numpy()][:, 1:]
    rows = {"carry model (tracking only)": roc_auc_score(yk[ct], cr.p_keep[ct])}
    for lab, f in {"SkillCorner pressure at start + distance": lambda d: np.column_stack([np.log1p(d.dist), oh(d.p0)])}.items():
        lr = LogisticRegression().fit(f(cr[~ct]), yk[~ct]); rows[lab] = roc_auc_score(yk[ct], lr.predict_proba(f(cr[ct]))[:, 1])
    model = {**old, "hazard": H_FIT}
    if refit:   # CARRY_SPEED and DEF_DELAY, as in the notebook
        spd = pd.Series(np.linalg.norm(MOMENTS["pv"], axis=1) / MOMENTS["vmax_c"]).groupby(MOMENTS["carry"]).max()
        dst = pd.Series(MOMENTS["dist"]).groupby(MOMENTS["carry"]).first()
        model["carry_speed"] = float(np.median(spd[dst >= 15]))
        model["max_duration_s"] = float(np.percentile(pd.Series(MOMENTS["carry"]).value_counts() * DT, 95))
    return model, pd.Series(rows, name="held-out AUC, ball kept to the end of the carry")

def run(refit=False, matches=None):
    """Extract frames, build the datasets and fit (refit=True) or load (refit=False) the three models.
    Returns the held-out results. Refitting writes models/*.json, which the model module reads on import."""
    import pickle
    cached = CACHE / "fitting_fast.pkl"
    if not refit and matches is None and cached.exists():      # fast mode, already scored once
        return pickle.load(open(cached, "rb"))
    matches = matches or all_matches()
    for m in matches:
        extract(m)
    PASSES, STARTS = build_datasets(matches)
    is_test = np.isin(PASSES["m"], TEST); y = PASSES["completed"].astype(float)
    TR = {k: v[~is_test] for k, v in PASSES.items()}; TE = {k: v[is_test] for k, v in PASSES.items()}
    saved = json.load(open(FITTED / "pitch_control_settings.json"))
    FIT = fit_settings(TR, y[~is_test]) if refit else saved["settings"]
    rows = {}
    for lab, th in [("literature settings", DEFAULTS), ("fitted settings", FIT)]:
        rows[lab] = pass_scores(TE, y[is_test], th)[0]
    sc = TE["sc_xpass"].astype(float); ok = ~np.isnan(sc)
    rows["SkillCorner xpass_completion"] = {"AUC": roc_auc_score(y[is_test][ok], sc[ok]),
                                            "log-loss": log_loss(y[is_test][ok], np.clip(sc[ok], 1e-4, 1 - 1e-4)),
                                            "Brier": brier_score_loss(y[is_test][ok], sc[ok])}
    pass_table = pd.DataFrame(rows).T
    calib = calibration(pass_scores(TE, y[is_test], FIT)[1], y[is_test])
    out = {"settings": FIT, "defaults": DEFAULTS, "pass_table": pass_table, "calibration": calib,
           "n_test_passes": int(is_test.sum())}
    if refit:
        json.dump({**saved, "settings": FIT}, open(FITTED / "pitch_control_settings.json", "w"), indent=2)
        vmodel, vres = fit_value(STARTS, FIT); json.dump(vmodel, open(FITTED / "value_model.json", "w"))
        cmodel, cres = fit_carry(carry_moments(matches), FIT, refit=True)
        json.dump(cmodel, open(FITTED / "carry_model.json", "w"), indent=2)
        out.update(value_table=vres, carry_table=cres)
    else:                               # fast mode: the value regression is cheap, so it is re-run (but not saved)
        out["value_table"] = fit_value(STARTS, FIT)[1]
        cmodel, cres = fit_carry(carry_moments(matches), FIT, refit=False); out["carry_table"] = cres   # the baseline is fitted on training carries
        pickle.dump(out, open(cached, "wb"))
    return out
