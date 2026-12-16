"""The defensive-shape model: pitch control, value, carries, integrity, danger and danger attribution.

Built from the research notebooks (defensive_shape_integrity.ipynb Sections 1-6 and 8b-8f, and attr_core.py).
The model works on one match at a time: `use_match(match_id)` loads it and sets the module-level tables
(`events`, `pp`, `PHYS`, ...) that the functions below read. Coordinates follow SkillCorner's: metres from the
centre spot; every state is rotated so the attacking team plays towards +x.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment
from scipy.optimize import linear_sum_assignment as _lsa
from scipy.spatial import Delaunay
from scipy.stats import spearmanr

from .config import DATA, MODELS

FITTED_DIR = MODELS




# ---------------------------------------------------------------- 1. loading a match
HALF_L, HALF_W = 52.5, 34.0     # one standard grid for every match (pitches in this data are 104–106 × 68 m)
PHYS_AGG = pd.read_csv(DATA / "aggregates" / "aus1league_physicalaggregates_20242025.csv") \
    .groupby("player_id")[["psv99", "timetosprint_top3"]].mean()

def load_match(match_id):
    """Load one match: metadata, events, each player's physical profile and the tracking file.
    Sets the module-level variables the rest of the notebook uses, so the model can be run on any match."""
    global MATCH_ID, MDIR, match, events, home_id, away_id, team_name, players, pid_team, pid_name, goalkeepers, PHYS, \
        TRACK_LINES, FRAMES
    MATCH_ID = int(match_id); MDIR = DATA / "matches" / str(MATCH_ID)
    tracking_path = MDIR / f"{MATCH_ID}_tracking_extrapolated.jsonl"
    derived = DATA / "derived" / "frames" / f"{MATCH_ID}.parquet"     # written by the fitting notebook
    has_raw = tracking_path.exists() and tracking_path.stat().st_size > 10_000
    assert has_raw or derived.exists(), f"{tracking_path} is missing or a Git LFS pointer: run `git lfs pull` in the SkillCorner opendata clone."
    match = json.load(open(MDIR / f"{MATCH_ID}_match.json"))
    events = pd.read_csv(MDIR / f"{MATCH_ID}_dynamic_events.csv", low_memory=False)
    home_id, away_id = match["home_team"]["id"], match["away_team"]["id"]
    team_name = {home_id: match["home_team"]["short_name"], away_id: match["away_team"]["short_name"]}
    players = pd.DataFrame([{
        "player_id": p["id"], "name": p["short_name"], "team_id": p["team_id"],
        "role": p["player_role"]["name"], "position_group": p["player_role"]["position_group"],
    } for p in match["players"]])
    pid_team = players.set_index("player_id")["team_id"].to_dict()
    pid_name = players.set_index("player_id")["name"].to_dict()
    goalkeepers = set(players.loc[players.role == "Goalkeeper", "player_id"])
    # physical profile (Section 3 explains these)
    players = players.join(PHYS_AGG, on="player_id")
    for col in ["psv99", "timetosprint_top3"]:
        players[col] = players[col].fillna(players.groupby("position_group")[col].transform("median")).fillna(PHYS_AGG[col].median())
    players["vmax"] = players.psv99 / 3.6
    players["amax"] = np.clip((25 / 3.6) / players.timetosprint_top3, 3.0, 7.0)
    PHYS = players.set_index("player_id")[["vmax", "amax"]]
    # raw tracking lines, parsed on demand (line index == frame number) — or, if only the fitting notebook's
    # extracted frames are available, those (they cover every possession's start and end frame)
    TRACK_LINES, FRAMES = None, None
    if has_raw:
        with open(tracking_path) as f:
            TRACK_LINES = f.readlines()
        assert json.loads(TRACK_LINES[1000])["frame"] == 1000
    else:
        FRAMES = {f: g for f, g in pd.read_parquet(derived).groupby("frame")}

def get_frame(fr):
    """{player_id: (x, y, is_detected)} and the ball's (x, y) or None, for one frame."""
    if TRACK_LINES is not None:
        r = json.loads(TRACK_LINES[fr])
        b = r["ball_data"]
        return ({p["player_id"]: (p["x"], p["y"], p["is_detected"]) for p in r["player_data"]},
                (b["x"], b["y"]) if b["x"] is not None else None)
    g = FRAMES[fr]
    pl = g[g.player_id != -1]; bl = g[g.player_id == -1]
    return (dict(zip(pl.player_id, zip(pl.x, pl.y, pl.is_detected))),
            (bl.x.iloc[0], bl.y.iloc[0]) if len(bl) else None)



# ---------------------------------------------------------------- coordinates
def frame_state(frame, attacking_team_id, attacking_side):
    """Positions + velocities of all players and the ball at `frame`, in the attacking frame of reference."""
    flip = -1.0 if attacking_side == "right_to_left" else 1.0
    rows = []
    for fr in (frame - 2, frame, frame + 2):           # +/- 0.2 s for a smoothed velocity
        pl, b = get_frame(fr)
        rows.append({pid: (x * flip, y * flip, det) for pid, (x, y, det) in pl.items()})
        if fr == frame:
            ball = np.array([b[0] * flip, b[1] * flip]) if b is not None else None
    prev, cur, nxt = rows
    out = []
    for pid, (x, y, det) in cur.items():
        if pid not in pid_team:
            continue
        a = prev.get(pid, (x, y, det)); c = nxt.get(pid, (x, y, det))
        vx, vy = (c[0] - a[0]) / 0.4, (c[1] - a[1]) / 0.4
        out.append({"player_id": pid, "x": x, "y": y, "vx": vx, "vy": vy, "detected": det,
                    "attacking": pid_team[pid] == attacking_team_id, "gk": pid in goalkeepers})
    st = pd.DataFrame(out)
    st["name"] = st.player_id.map(pid_name)
    return st, ball



# ---------------------------------------------------------------- 2. value surface
GRID_X = np.arange(-HALF_L + 0.5, HALF_L, 1.0)
GRID_Y = np.arange(-HALF_W + 0.5, HALF_W, 1.0)
GX, GY = np.meshgrid(GRID_X, GRID_Y)                     # shape (68, 105)
CELLS = np.column_stack([GX.ravel(), GY.ravel()])        # (7140, 2)

def build_value_surface(bin_m=3.0, smooth=2.5):
    frames = []
    for f in sorted((DATA / "matches").glob("*/*_dynamic_events.csv")):
        e = pd.read_csv(f, usecols=["event_type", "x_start", "y_start", "possession_epv_for_start"], low_memory=False)
        frames.append(e[e.event_type == "player_possession"].dropna())
    e = pd.concat(frames)
    xb = np.arange(-HALF_L, HALF_L + bin_m, bin_m); yb = np.arange(-HALF_W, HALF_W + bin_m, bin_m)
    s, _, _ = np.histogram2d(e.x_start, e.y_start, [xb, yb], weights=e.possession_epv_for_start)
    n, _, _ = np.histogram2d(e.x_start, e.y_start, [xb, yb])
    prior = e.possession_epv_for_start.median()
    k = 5.0                                              # shrink sparse bins toward the median
    m = (s + k * prior) / (n + k)
    m = gaussian_filter(m, smooth, mode="nearest")
    from scipy.interpolate import RegularGridInterpolator
    xc = (xb[:-1] + xb[1:]) / 2; yc = (yb[:-1] + yb[1:]) / 2
    f = RegularGridInterpolator((xc, yc), m, bounds_error=False, fill_value=None)
    return f(np.column_stack([GX.ravel(), GY.ravel()])).reshape(GX.shape), len(e)   # (68, 105)

VALUE_FILE = FITTED_DIR / "value_model.json"
if VALUE_FILE.exists():
    VALUE_MODEL = json.load(open(VALUE_FILE))
    V = np.array(VALUE_MODEL["V_loc"]); n_obs = VALUE_MODEL["n_train"]
else:
    VALUE_MODEL = None
    V, n_obs = build_value_surface()
V_flat = V.ravel()
V_opp_flat = V[::-1, ::-1].ravel()                       # value to the opponent if the ball is lost here

def value_at(xy):
    ix = np.clip(np.round(xy[..., 0] + HALF_L - 0.5).astype(int), 0, len(GRID_X) - 1)
    iy = np.clip(np.round(xy[..., 1] + HALF_W - 0.5).astype(int), 0, len(GRID_Y) - 1)
    return V[iy, ix]



# ---------------------------------------------------------------- 4. pitch control settings
DEFAULT_SETTINGS = dict(T_REACT=0.5, OMEGA=2 * np.pi, V_BALL=15.0, SIGMA=0.45, TIE_BREAK=0.3,
                        V_LOFT=12.0, T_HANG=0.6, LOFT_CONTROL=0.8, RUN_CREDIT=1.0, ACC_SCALE=1.0)
SETTINGS_FILE = FITTED_DIR / "pitch_control_settings.json"
SETTINGS = dict(DEFAULT_SETTINGS)
if SETTINGS_FILE.exists():
    SETTINGS.update(json.load(open(SETTINGS_FILE))["settings"])


T_REACT, OMEGA, V_BALL, SIGMA = SETTINGS["T_REACT"], SETTINGS["OMEGA"], SETTINGS["V_BALL"], SETTINGS["SIGMA"]
V_LOFT, T_HANG, LOFT_CONTROL, LOFT_MIN_DIST = SETTINGS["V_LOFT"], SETTINGS["T_HANG"], SETTINGS["LOFT_CONTROL"], 15.0
TIE_BREAK = SETTINGS["TIE_BREAK"]     # weight on raw arrival time when both players beat the ball
RUN_CREDIT = SETTINGS["RUN_CREDIT"]   # how much of a receiver's projected run to credit (1 = arrives exactly on time)
ACC_SCALE = SETTINGS["ACC_SCALE"]     # multiplier on every player's acceleration
T_CONTROL = 1.0     # time a receiver needs to control the ball: the window a marker has to close them down
K_LOGIT = np.pi / (np.sqrt(3) * SIGMA)
sig = lambda z: 1.0 / (1.0 + np.exp(-z))

def time_to_reach(st, targets, facing=None):
    """(n_players, n_targets) arrival times using each player's own vmax / amax and facing."""
    pos = st[["x", "y"]].to_numpy(); vel = st[["vx", "vy"]].to_numpy()
    vmax = PHYS.loc[st.player_id, "vmax"].to_numpy()[:, None]
    amax = PHYS.loc[st.player_id, "amax"].to_numpy()[:, None] * ACC_SCALE
    p_r = pos + vel * T_REACT
    diff = targets[None, :, :] - p_r[:, None, :]
    d = np.linalg.norm(diff, axis=2)
    d_acc = vmax ** 2 / (2 * amax)
    t_run = np.where(d < d_acc, np.sqrt(2 * d / amax), vmax / amax + (d - d_acc) / vmax)
    t = T_REACT + t_run
    if facing is not None:
        f = facing / (np.linalg.norm(facing, axis=1, keepdims=True) + 1e-9)
        u = diff / (d[..., None] + 1e-9)
        ang = np.arccos(np.clip((u * f[:, None, :]).sum(2), -1, 1))
        t = t + np.where(d > 1.0, ang / OMEGA, 0.0)
    return t

def facing_from_motion(st, ball):
    """Estimated facing direction: direction of travel if moving (>1.5 m/s), otherwise facing the ball."""
    v = st[["vx", "vy"]].to_numpy()
    to_ball = ball[None, :] - st[["x", "y"]].to_numpy()
    moving = np.linalg.norm(v, axis=1) > 1.5
    return np.where(moving[:, None], v, to_ball)

# ---------------------------------------------------------------- 4b. context value, pitch control
def context_value(st, pts, T_pts):
    """V(c | state): the location value V(c) × a multiplier for the defensive situation at c, learned in
    defensive_shape_fitting.ipynb (Section 4b explains it). T_pts: every player's arrival time at each point."""
    base = value_at(pts)
    if VALUE_MODEL is None:
        return base
    vm = VALUE_MODEL
    dmask = (~st.attacking).to_numpy()                       # all defenders, goalkeeper included (as in the fit)
    pressure = np.clip(T_pts[dmask].min(0), 0, vm["pressure_cap_s"])
    dxy = st.loc[dmask, ["x", "y"]].to_numpy()
    nearest = np.log1p(np.clip(np.linalg.norm(pts[None] - dxy[:, None], axis=2).min(0), 0, vm["nearest_cap_m"]))
    goal = np.array([HALF_L, 0.0]); to_goal = goal - pts; to_def = dxy[:, None, :] - pts[None, :, :]
    cosang = (to_def * to_goal[None]).sum(2) / (np.linalg.norm(to_def, axis=2) * np.linalg.norm(to_goal, axis=1)[None] + 1e-9)
    closer = np.linalg.norm(dxy - goal, axis=1)[:, None] < np.linalg.norm(to_goal, axis=1)[None]
    ahead = ((cosang > np.cos(np.radians(vm["cone_deg"]))) & closer).sum(0)
    F = np.column_stack([pressure, nearest, ahead])
    close = np.exp(-np.linalg.norm(to_goal, axis=1) / vm["near_goal_scale_m"])
    X = np.column_stack([F, F * close[:, None]])
    return base * np.exp(vm["intercept"] + X @ np.array(list(vm["coef"].values())))

def ball_value(st, ball, facing):
    """Context value of where the ball is now."""
    b = np.atleast_2d(ball)
    return float(context_value(st, b, time_to_reach(st, b, facing))[0])

def pitch_control(st, ball, facing=None, carrier_id=None):
    """Returns dict with P_att, P_succ, P_keep and gain surfaces (68x105) and per-player time grids.
    gain = the better of passing (gain_pass) or carrying (gain_carry, Section 4c) to each cell."""
    if facing is None:
        facing = facing_from_motion(st, ball)
    T = time_to_reach(st, CELLS, facing)
    att = st.attacking.to_numpy()
    t_ball = np.linalg.norm(CELLS - ball, axis=1) / V_BALL
    eff = lambda t, tb: np.maximum(t, tb) + TIE_BREAK * t      # if both are there before the ball, the closer one still wins more often
    t_att = eff(T[att].min(0), t_ball)
    t_def = eff(T[~att].min(0), t_ball)
    p_att = sig(K_LOGIT * (t_def - t_att))

    # interception along the ball path (8 points between 15% and 90% of the way, at least 2 m from the ball)
    t_def_raw = T[~att].min(0)
    fr = np.linspace(0.15, 0.9, 8)
    pts = ball[None, None, :] + fr[None, :, None] * (CELLS[:, None, :] - ball[None, None, :])
    ix = np.clip(np.round(pts[..., 0] + HALF_L - 0.5).astype(int), 0, len(GRID_X) - 1)
    iy = np.clip(np.round(pts[..., 1] + HALF_W - 0.5).astype(int), 0, len(GRID_Y) - 1)
    t_ball_pts = np.linalg.norm(pts - ball, axis=2) / V_BALL
    far_enough = np.linalg.norm(pts - ball, axis=2) > 2.0
    p_int_pts = sig(K_LOGIT * (t_ball_pts - t_def_raw[iy * len(GRID_X) + ix])) * far_enough
    p_int = p_int_pts.max(1)
    p_ground = (1 - p_int) * p_att

    # lofted alternative: no interception, slower ball, harder first touch
    dist = np.linalg.norm(CELLS - ball, axis=1)
    t_loft = dist / V_LOFT + T_HANG
    p_att_loft = sig(K_LOGIT * (eff(T[~att].min(0), t_loft) - eff(T[att].min(0), t_loft)))
    p_loft = np.where(dist > LOFT_MIN_DIST, LOFT_CONTROL * p_att_loft, 0.0)
    p_succ = np.maximum(p_ground, p_loft)

    v_ball = ball_value(st, ball, facing)
    v_ctx = context_value(st, CELLS, T)                  # V(c | state): Section 4b
    gain = p_succ * v_ctx - (1 - p_succ) * V_opp_flat - v_ball
    car = carry_options(st, ball, T, v_ctx, v_ball, carrier_id)       # Section 4c
    shp = V.shape
    return {"p_att": p_att.reshape(shp), "p_succ": p_succ.reshape(shp), "gain": np.maximum(gain, car["gain"]).reshape(shp),
            "gain_pass": gain.reshape(shp), "gain_carry": car["gain"].reshape(shp), "p_keep": car["p_keep"].reshape(shp),
            "p_any": np.maximum(p_succ, car["p_keep"]).reshape(shp), "carrier": car["carrier"],
            "v_ctx": v_ctx.reshape(shp), "T": T, "facing": facing, "v_ball": v_ball, "t_ball": t_ball.reshape(shp)}

# ---------------------------------------------------------------- 4c. carries
CARRY_FILE = FITTED_DIR / "carry_model.json"            # written by defensive_shape_fitting.ipynb, Section 6
CARRY = json.load(open(CARRY_FILE)) if CARRY_FILE.exists() else None
CARRY_BALL_DIST = 1.5                                      # m: the attacker this close to the ball is the carrier

def grid_index(xy):
    """Flat index of the grid cell containing each point (clipped to the pitch)."""
    xy = np.asarray(xy, float)
    ix = np.clip(np.round(xy[..., 0] + HALF_L - 0.5).astype(int), 0, len(GRID_X) - 1)
    iy = np.clip(np.round(xy[..., 1] + HALF_W - 0.5).astype(int), 0, len(GRID_Y) - 1)
    return iy * len(GRID_X) + ix

def carrier_time(st, r, targets):
    """Time for the carrier (row r of st) to run to each target with the ball: no reaction delay, slower than top speed."""
    pos = st[["x", "y"]].to_numpy()[r]; vel = st[["vx", "vy"]].to_numpy()[r]; pid = st.player_id.iloc[r]
    vmax = PHYS.loc[pid, "vmax"] * CARRY["carry_speed"]; amax = PHYS.loc[pid, "amax"] * ACC_SCALE
    diff = targets - pos; d = np.linalg.norm(diff, axis=-1); d_acc = vmax ** 2 / (2 * amax)
    t = np.where(d < d_acc, np.sqrt(2 * d / amax), vmax / amax + (d - d_acc) / vmax)
    f = vel if np.linalg.norm(vel) > 1.5 else np.zeros(2)        # as in the fit: no facing when standing
    f = f / (np.linalg.norm(f) + 1e-9); u = diff / (d[..., None] + 1e-9)
    return t + np.where(d > 1.0, np.arccos(np.clip((u * f).sum(-1), -1, 1)) / OMEGA, 0.0)

def carry_options(st, ball, T, v_ctx, v_ball, carrier_id=None):
    """P_keep and the gain of carrying the ball to every cell (Section 4c)."""
    n = len(CELLS); none = {"p_keep": np.zeros(n), "gain": np.full(n, -np.inf), "carrier": None}
    if CARRY is None:
        return none
    att = st.attacking.to_numpy(); xy = st[["x", "y"]].to_numpy()
    if carrier_id is not None:
        rows = np.where((st.player_id == carrier_id).to_numpy())[0]
    else:
        d_ball = np.linalg.norm(xy - ball, axis=1)
        rows = np.where(att & (d_ball <= CARRY_BALL_DIST))[0]
        rows = rows[np.argsort(d_ball[rows])]
    if not len(rows):
        return none
    r = rows[0]
    fr = np.array(CARRY["fracs"])
    pts = xy[r][None, None, :] + fr[None, :, None] * (CELLS[:, None, :] - xy[r][None, None, :])     # (cells, 11, 2)
    tc = carrier_time(st, r, pts)                                                                   # (cells, 11)
    hz = CARRY["hazard"]; k = np.pi / (np.sqrt(3) * hz["SIGMA"])
    t_def = T[~att][:, grid_index(pts)]                                                             # (defenders, cells, 11)
    lam = hz["BASE"] + hz["RATE"] * sig(k * (hz["MARGIN"] - (t_def + CARRY["def_delay"] - tc[None]))).sum(0)
    seg = 0.5 * (lam[:, 1:] + lam[:, :-1]) * np.diff(tc, axis=1).clip(0)                            # risk in each stretch
    p_keep = np.exp(-seg.sum(1))
    reach = tc[:, -1] <= CARRY["max_duration_s"]
    p_keep = np.where(reach, p_keep, 0.0)
    # if the ball is lost, where: weight each stretch of the path by its share of the risk
    w = seg / (seg.sum(1, keepdims=True) + 1e-12)
    v_opp_loss = (w * V_opp_flat[grid_index(0.5 * (pts[:, 1:] + pts[:, :-1]))]).sum(1)
    gain = np.where(reach, p_keep * v_ctx - (1 - p_keep) * v_opp_loss - v_ball, -np.inf)
    return {"p_keep": p_keep, "gain": gain, "carrier": int(r)}

# ---------------------------------------------------------------- 5. integrity (protection) and the old tile score
MAX_LINK = 30.0
# integrity design choices (chosen on training matches in Section 8b — see "Choosing the integrity definition")
PROT_ZONE = "ballgoal"   # "ballgoal": cells at or beyond the ball; "half": the defending half; "all": whole pitch
PROT_WEIGHT = "V"        # weight each cell by V or by V² (V² concentrates on the most dangerous space)
MARK_AGG = "mean"        # "mean": danger-weighted mean coverage; "d3": weight by danger³; "worst": the most dangerous free attacker
INTEGRITY = "protection"  # "protection", or "geometric" = √(protection × marking). Section 8b explains the choice.
INTEGRITY_ACTIONS = "pass+carry"   # deny passes and carries (P_any), or "pass" for passes only (P_succ)

def defensive_tiling(st, ball, pc):
    d = st[(~st.attacking) & (~st.gk)].reset_index(drop=True)
    pts = d[["x", "y"]].to_numpy()
    tri = Delaunay(pts)
    p_def = 1 - pc["p_att"]
    tiles = []
    for s in tri.simplices:
        poly = pts[s]
        # cells inside the triangle
        inside = Delaunay(poly).find_simplex(CELLS) >= 0
        e1, e2 = poly[1] - poly[0], poly[2] - poly[0]
        area = 0.5 * abs(e1[0] * e2[1] - e1[1] * e2[0])
        strength = p_def.ravel()[inside].mean() if inside.any() else np.nan
        max_edge = max(np.linalg.norm(poly[a] - poly[b]) for a, b in ((0, 1), (1, 2), (0, 2)))
        tiles.append({"verts": poly, "area": area, "strength": strength, "stretched": max_edge > MAX_LINK,
                      "players": d.player_id.to_numpy()[s]})
    edges = set()
    for s in tri.simplices:
        for a, b in ((0, 1), (1, 2), (0, 2)):
            edges.add(tuple(sorted((s[a], s[b]))))
    links = []
    for a, b in edges:
        if np.linalg.norm(pts[b] - pts[a]) > MAX_LINK:
            continue
        line = pts[a] + np.linspace(0.1, 0.9, 9)[:, None] * (pts[b] - pts[a])
        ix = np.clip(np.round(line[:, 0] + HALF_L - 0.5).astype(int), 0, len(GRID_X) - 1)
        iy = np.clip(np.round(line[:, 1] + HALF_W - 0.5).astype(int), 0, len(GRID_Y) - 1)
        links.append({"a": pts[a], "b": pts[b], "length": np.linalg.norm(pts[b] - pts[a]),
                      "strength": p_def[iy, ix].min()})
    tiles = pd.DataFrame(tiles); links = pd.DataFrame(links)
    core = tiles[~tiles.stretched & tiles.strength.notna()]
    integrity = (core.strength * core.area).sum() / core.area.sum() if len(core) else np.nan

    # individual quality: marking + orientation
    att = st[st.attacking & ~st.gk]
    idx_def = np.where((~st.attacking) & (~st.gk))[0]
    T_att_locs = time_to_reach(st.iloc[idx_def], att[["x", "y"]].to_numpy(), pc["facing"][idx_def])
    dd = np.linalg.norm(d[["x", "y"]].to_numpy()[:, None] - att[["x", "y"]].to_numpy()[None], axis=2)
    nearest = dd.argmin(1)
    tgt = att[["x", "y"]].to_numpy()[nearest]
    t_ball_tgt = np.linalg.norm(tgt - ball, axis=1) / V_BALL
    t_def_tgt = T_att_locs[np.arange(len(d)), nearest]
    goal = np.array([HALF_L, 0.0])
    goal_side = ((goal - tgt) * (d[["x", "y"]].to_numpy() - tgt)).sum(1) > 0
    marking = sig(K_LOGIT * (t_ball_tgt + T_CONTROL - t_def_tgt)) * np.where(goal_side, 1.0, 0.5)
    f = pc["facing"][idx_def]; f = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-9)
    to_ball = ball - d[["x", "y"]].to_numpy(); to_ball /= (np.linalg.norm(to_ball, axis=1, keepdims=True) + 1e-9)
    orientation = (1 + (f * to_ball).sum(1)) / 2
    indiv = d[["player_id", "name", "x", "y"]].assign(
        nearest_attacker=att.name.to_numpy()[nearest], dist_m=dd.min(1).round(1),
        goal_side=goal_side, marking=marking.round(2), orientation=orientation.round(2))
    # ---------- integrity v2 = √(protection × marking) ----------
    # protection: how well the defence denies passes into the valuable space between the ball and goal
    zone = {"ballgoal": CELLS[:, 0] >= ball[0] - 5, "half": CELLS[:, 0] >= 0, "all": np.ones(len(CELLS), bool)}[PROT_ZONE]
    w = (V_flat if PROT_WEIGHT == "V" else V_flat ** 2)[zone]
    protection_pass = float((w * (1 - pc["p_succ"].ravel()[zone])).sum() / w.sum())
    protection = float((w * (1 - pc["p_any"].ravel()[zone])).sum() / w.sum()) if INTEGRITY_ACTIONS == "pass+carry" else protection_pass
    # marking by assignment: each defender takes one attacker (Hungarian algorithm on arrival times);
    # an attacker nobody is assigned to counts as completely free
    att_all = st[st.attacking & ~st.gk].reset_index(drop=True)
    carrier = int(np.argmin(np.linalg.norm(att_all[["x", "y"]].to_numpy() - ball, axis=1)))
    tgt_att = att_all.drop(index=carrier).reset_index(drop=True)
    axy = tgt_att[["x", "y"]].to_numpy()
    T_da = time_to_reach(st.iloc[idx_def], axy, pc["facing"][idx_def])
    r_, c_ = linear_sum_assignment(T_da)
    t_ball_a = np.linalg.norm(axy - ball, axis=1) / V_BALL
    gs = ((goal - axy[c_]) * (d[["x", "y"]].to_numpy()[r_] - axy[c_])).sum(1) > 0
    covered = np.zeros(len(tgt_att)); assigned = np.array([None] * len(tgt_att), dtype=object)
    covered[c_] = sig(K_LOGIT * (t_ball_a[c_] + T_CONTROL - T_da[r_, c_])) * np.where(gs, 1.0, 0.5)
    assigned[c_] = d.name.to_numpy()[r_]
    danger = value_at(axy)                                # how dangerous each attacker's position is
    if MARK_AGG == "worst":
        marking_assigned = float(1 - np.max(danger / danger.max() * (1 - covered)))
    else:
        wd = danger if MARK_AGG == "mean" else danger ** 3
        marking_assigned = float((wd * covered).sum() / wd.sum())
    marks = tgt_att[["name", "x", "y"]].assign(assigned_defender=assigned, covered=covered.round(2),
                                               danger=danger.round(3)).sort_values("danger", ascending=False)
    free = marks.assign(free=(1 - marks.covered) * marks.danger).sort_values("free", ascending=False).iloc[0]
    integ = protection if INTEGRITY == "protection" else float(np.sqrt(protection * marking_assigned))
    return {"tiles": tiles, "links": links, "integrity": integ, "free_attacker": free["name"],
            "free_attacker_covered": float(free.covered),
            "integrity_old": integrity, "protection": protection, "protection_pass": protection_pass, "marking_assigned": marking_assigned,
            "marks": marks, "players": indiv,
            "links_broken": int((links.strength < 0.5).sum()), "n_links": len(links),
            "n_stretched": int(tiles.stretched.sum())}

# ---------------------------------------------------------------- 6. evaluating one state
pp = po_all = runs_all = None          # set by use_match
MAX_PROJ_T = 2.0      # never project a receiver more than 2 s ahead
MOVING = 2.0          # m/s: below this, a player counts as standing

def project_receiver(opt, st, ball, frame):
    """Where an option's player will be when a ground pass reaches them, and when they get there.
    Returns (xy, arrival_time or None, row index in `st` or None, method)."""
    m = np.where((st.player_id == opt.player_id).to_numpy())[0]
    if not len(m):                                   # not in the tracking frame: fall back to the event's location
        return np.array([opt.x_end, opt.y_end]), None, None, "event location"
    r = m[0]
    p = st.iloc[r][["x", "y"]].to_numpy(float); v = st.iloc[r][["vx", "vy"]].to_numpy(float)
    run_id = opt.associated_off_ball_run_event_id
    run = runs_all.loc[run_id] if pd.notna(run_id) and run_id in runs_all.index else None
    if run is not None and run.frame_end > frame:
        end_pt = np.array([run.x_end, run.y_end]); t_left = (run.frame_end - frame) / 10
        pos = lambda t: p + (end_pt - p) * min(1.0, t / max(t_left, 0.1))
        method = "run"
    elif np.linalg.norm(v) > MOVING:
        pos = lambda t: p + v * min(t, MAX_PROJ_T)
        method = "velocity"
    else:
        return p, None, r, "standing"
    t = np.linalg.norm(p - ball) / V_BALL
    for _ in range(8):                               # solve t = |pos(t) - ball| / ball speed
        t = np.linalg.norm(pos(t) - ball) / V_BALL
    q = pos(t)
    q = np.clip(q, [-HALF_L, -HALF_W], [HALF_L, HALF_W])
    return q, t, r, method

def value_points(st, ball, pts, facing, recv=None):
    """P_succ and gain at a handful of target points (same model as pitch_control, evaluated exactly at each point).
    recv: per point, (row of the receiver in `st`, arrival time) — the receiver's race time becomes the run's arrival time."""
    pts = np.atleast_2d(np.asarray(pts, float))
    T = time_to_reach(st, pts, facing)
    if recv is not None:
        for j, (ri, rt) in enumerate(recv):
            if ri is not None and rt is not None and not np.isnan(rt):
                rt_eff = rt + (1 - RUN_CREDIT) * max(0.0, T[ri, j] - rt)   # RUN_CREDIT = 1: arrives exactly on time
                T[ri, j] = min(T[ri, j], rt_eff)
    att = st.attacking.to_numpy()
    eff = lambda t, tb: np.maximum(t, tb) + TIE_BREAK * t
    d_ball = np.linalg.norm(pts - ball, axis=1)
    t_ball = d_ball / V_BALL
    p_att = sig(K_LOGIT * (eff(T[~att].min(0), t_ball) - eff(T[att].min(0), t_ball)))
    # interception: defenders' own arrival times at 8 checkpoints along each pass
    fr = np.linspace(0.15, 0.9, 8)
    path = ball[None, None, :] + fr[None, :, None] * (pts[:, None, :] - ball[None, None, :])
    d_path = np.linalg.norm(path - ball, axis=2)
    T_path = time_to_reach(st[~att], path.reshape(-1, 2), facing[~att]).min(0).reshape(len(pts), len(fr))
    p_int = (sig(K_LOGIT * (d_path / V_BALL - T_path)) * (d_path > 2.0)).max(1)
    p_ground = (1 - p_int) * p_att
    t_loft = d_ball / V_LOFT + T_HANG
    p_att_loft = sig(K_LOGIT * (eff(T[~att].min(0), t_loft) - eff(T[att].min(0), t_loft)))
    p_loft = np.where(d_ball > LOFT_MIN_DIST, LOFT_CONTROL * p_att_loft, 0.0)
    p_succ = np.maximum(p_ground, p_loft)
    v_pts = context_value(st, pts, T)
    gain = p_succ * v_pts - (1 - p_succ) * value_at(-pts) - ball_value(st, ball, facing)
    return p_succ, gain, v_pts

def real_options(ev, st, ball, frame, facing):
    """Every teammate available at the moment of the pass, projected forward and valued. One row per option."""
    o = po_all[(po_all.associated_player_possession_event_id == ev.event_id) &
               ((po_all.passing_option_at_pass_moment == True) | (po_all.targeted == True))]
    o = o.sort_values("targeted").drop_duplicates("player_id", keep="last")
    rows = []
    for opt in o.itertuples():
        q, t, r, method = project_receiver(opt, st, ball, frame)
        rows.append({"player": opt.player_name, "player_id": opt.player_id, "targeted": bool(opt.targeted),
                     "received": opt.received == True, "x": q[0], "y": q[1], "method": method, "t_arrive": t, "row": r,
                     "now_x": st.iloc[r].x if r is not None else opt.x_end, "now_y": st.iloc[r].y if r is not None else opt.y_end,
                     "sc_xthreat": opt.xthreat, "sc_xpass": opt.xpass_completion})
    df = pd.DataFrame(rows)
    if len(df):
        pts = df[["x", "y"]].to_numpy(float)
        df["p_succ"], df["gain"], df["v_target"] = value_points(st, ball, pts, facing, list(zip(df.row, df.t_arrive)))
        df["sc_value"] = df.sc_xthreat * df.sc_xpass          # SkillCorner's expected threat of the option
    return df

def evaluate_state(i, with_tiling=True, judge_carry=False):
    """Evaluate possession i (row in `pp`) at its release frame. judge_carry: also value the carry that
    came before it (from the possession's first frame to the release), when there was one."""
    ev = pp.loc[i]
    frame = int(ev.frame_end)
    st, ball = frame_state(frame, ev.team_id, ev.attacking_side)
    if ball is None:
        ball = np.array([ev.x_end, ev.y_end])
    pc = pitch_control(st, ball, carrier_id=ev.player_id)
    tl = defensive_tiling(st, ball, pc) if with_tiling else None

    gain = pc["gain"]
    best = np.unravel_index(np.argmax(gain), gain.shape)
    out = {"i": i, "frame": frame, "event_id": ev.event_id, "minute": ev.minute_start, "player": ev.player_name,
           "team": ev.team_shortname, "team_id": ev.team_id, "end_type": ev.end_type, "v_ball": pc["v_ball"],
           "threat_available": gain.max(), "best_xy": (GRID_X[best[1]], GRID_Y[best[0]]),
           "threat_pass": pc["gain_pass"].max(), "best_action": "carry" if pc["gain_carry"].max() > pc["gain_pass"].max() else "pass",
           "pass_completed": ev.pass_outcome == "successful" if ev.end_type == "pass" else np.nan,
           "epv_start": ev.possession_epv_for_start, "pass_epv_delta": ev.pass_epv_delta_for}
    if tl is not None:
        out.update(integrity=tl["integrity"], integrity_old=tl["integrity_old"], protection=tl["protection"],
                   protection_pass=tl["protection_pass"],
                   free_attacker=tl["free_attacker"], free_attacker_covered=tl["free_attacker_covered"],
                   marking_assigned=tl["marking_assigned"], links_broken=tl["links_broken"], n_links=tl["n_links"],
                   n_stretched=tl["n_stretched"], marking=tl["players"].marking.mean(),
                   orientation=tl["players"].orientation.mean())

    blank = dict(real_xy=None, real_gain=np.nan, real_p_succ=np.nan, real_reward=np.nan, target_source=None,
                 target_method=None, option_rank=np.nan, n_options=0, option_percentile=np.nan, cell_percentile=np.nan,
                 picked_model_best=np.nan, sc_best_is_model_best=np.nan, p_succ_at_release_pos=np.nan,
                 p_succ_at_reception=np.nan, gain_at_reception=np.nan, options=pd.DataFrame())
    out.update(blank)
    out.update(real_carry_gain=np.nan, real_carry_p_keep=np.nan, carry_start_frame=np.nan, carry_threat_start=np.nan,
               carry_m=np.nan, real_carry_end=None)
    if judge_carry and CARRY is not None and ev.carry == True and ev.distance_covered >= CARRY["min_distance_m"]:
        st0, b0 = frame_state(int(ev.frame_start), ev.team_id, ev.attacking_side)
        end_ = st.loc[st.player_id == ev.player_id, ["x", "y"]].to_numpy()
        if b0 is not None and len(end_):
            pc0 = pitch_control(st0, b0, carrier_id=ev.player_id)
            if pc0["carrier"] is not None:
                k_ = grid_index(end_[0])
                out.update(real_carry_gain=float(pc0["gain_carry"].ravel()[k_]), real_carry_p_keep=float(pc0["p_keep"].ravel()[k_]),
                           carry_start_frame=int(ev.frame_start), carry_threat_start=float(pc0["gain"].max()), real_carry_end=tuple(end_[0]),
                           carry_m=float(np.linalg.norm(end_[0] - st0[["x", "y"]].to_numpy()[pc0["carrier"]])))
    if ev.end_type != "pass":
        return out, st, ball, pc, tl

    opts = real_options(ev, st, ball, frame, pc["facing"])
    reachable = pc["p_succ"] > 0.05
    real = opts[opts.targeted] if len(opts) else opts
    if len(real):
        r = real.iloc[0]
        others = opts[~opts.targeted]
        out.update(real_xy=(r.x, r.y), real_gain=r.gain, real_p_succ=r.p_succ,
                   real_reward=float(r.v_target - pc["v_ball"]),
                   target_source="targeted option", target_method=r.method, options=opts, n_options=len(opts),
                   option_rank=int((others.gain > r.gain).sum() + 1),
                   option_percentile=(others.gain < r.gain).mean() if len(others) else np.nan,
                   cell_percentile=(pc["gain_pass"][reachable] < r.gain).mean(),
                   picked_model_best=bool(r.gain >= opts.gain.max()) if len(others) else np.nan,
                   sc_best_is_model_best=bool(opts.gain.idxmax() == opts.sc_value.idxmax())
                       if len(others) and opts.sc_value.notna().all() else np.nan)
        # the two older target choices, kept for the before/after comparison in Section 8
        out["p_succ_at_release_pos"] = value_points(st, ball, [[r.now_x, r.now_y]], pc["facing"])[0][0]
    nxt = pp.loc[i + 1] if i + 1 < len(pp) else None
    if nxt is not None and nxt.team_id == ev.team_id:
        rec = np.array([nxt.x_start, nxt.y_start])
        ps_rec, g_rec, v_rec = value_points(st, ball, [rec], pc["facing"])
        out["p_succ_at_reception"], out["gain_at_reception"] = ps_rec[0], g_rec[0]
        if not len(real):                            # no targeted option recorded: fall back to the reception point
            out.update(real_xy=tuple(rec), real_gain=g_rec[0], real_p_succ=ps_rec[0],
                       real_reward=float(v_rec[0] - pc["v_ball"]), target_source="next possession",
                       cell_percentile=(pc["gain_pass"][reachable] < g_rec[0]).mean())
    return out, st, ball, pc, tl



# ---------------------------------------------------------------- 8b-8f: match switching, outcomes, danger
from .config import TEST_MATCHES

def use_match(m_):
    """Load a match and rebuild the possession / option / run tables evaluate_state relies on."""
    global pp, po_all, runs_all
    load_match(m_)
    pp = events[events.event_type == "player_possession"].sort_values("frame_start").reset_index(drop=True)
    po_all = events[events.event_type == "passing_option"]
    runs_all = events[events.event_type == "off_ball_run"].set_index("event_id")

def components(st, ball, pc, tl):
    """Every protection / marking variant for one state, so the definitions can be compared on the same states."""
    out = {}
    for pre, deny in [("prot", 1 - pc["p_succ"].ravel()), ("protc", 1 - pc["p_any"].ravel())]:   # passes only / passes + carries
        for zname, zone in [("ballgoal", CELLS[:, 0] >= ball[0] - 5), ("half", CELLS[:, 0] >= 0), ("all", np.ones(len(CELLS), bool))]:
            for wname, w in [("V", V_flat), ("V2", V_flat ** 2)]:
                out[f"{pre}_{zname}_{wname}"] = float((w[zone] * deny[zone]).sum() / w[zone].sum())
    cov = tl["marks"].covered.to_numpy(float); dg = tl["marks"].danger.to_numpy(float)
    out["mark_mean"] = float((dg * cov).sum() / dg.sum())
    out["mark_d3"] = float((dg ** 3 * cov).sum() / (dg ** 3).sum())
    out["mark_worst"] = float(1 - np.max(dg / dg.max() * (1 - cov)))
    return out

MATCH_ID_CASE = 1925299

END_TYPES_KEEP = {"shot", "foul_suffered"}

END_TYPES_LOSE = {"possession_loss", "clearance"}

RESTARTS = ("throw_in", "corner", "goal_kick", "free_kick", "kick_off")

is_restart = lambda v: isinstance(v, str) and v.startswith(RESTARTS)

def team_possessions(pp_):
    """Split player possessions (sorted by time) into team possessions as defined above.
    Returns one row per player possession: seq id, and the sequence's end and whether the ball was kept."""
    pp_ = pp_.copy().assign(_pp_row=pp_.index).sort_values("frame_start").reset_index(drop=True)
    seq, s = [], 0
    for k in range(len(pp_)):
        if k > 0:
            prev, cur = pp_.iloc[k - 1], pp_.iloc[k]
            if (cur.team_id != prev.team_id or prev.end_type in END_TYPES_KEEP | END_TYPES_LOSE
                    or is_restart(cur.game_interruption_before)):
                s += 1
        seq.append(s)
    pp_["seq"] = seq
    out = []
    for s_, g_ in pp_.groupby("seq"):
        last = g_.iloc[-1]; k_last = g_.index[-1]
        nxt = pp_.iloc[k_last + 1] if k_last + 1 < len(pp_) else None
        restart = nxt is not None and is_restart(nxt.game_interruption_before)
        if last.end_type in END_TYPES_KEEP | END_TYPES_LOSE:
            kept, end = last.end_type in END_TYPES_KEEP, last.end_type.replace("_", " ")
        elif nxt is None:
            kept, end = False, "end of half"
        elif nxt.team_id == last.team_id:                  # same team restarts: the ball went out off the opponent
            kept, end = True, "out, kept"
        else:                                              # the other team has it next
            kept, end = False, "out, lost" if restart else "pass lost"
        out.append({"seq": s_, "end": end, "kept": kept, "shot": last.end_type == "shot"})
    return pp_.merge(pd.DataFrame(out), on="seq").set_index("_pp_row").rename_axis(None)

def possession_outcomes(pp_):
    """For every player possession: the three targets, measured from its release."""
    tp = team_possessions(pp_)
    rows_ = {}
    for s_, g_ in tp.groupby("seq"):
        g_ = g_.sort_values("frame_start")
        epv_path = [(r.Index, v) for r in g_.itertuples() for v in (r.possession_epv_for_start, r.possession_epv_for_end) if pd.notna(v)]
        last_epv = epv_path[-1][1] if epv_path else np.nan
        for pos_, r in enumerate(g_.itertuples()):
            now = r.possession_epv_for_end if pd.notna(r.possession_epv_for_end) else r.possession_epv_for_start
            if pd.isna(now):
                continue
            later = [v for r2 in g_.iloc[pos_ + 1:].itertuples() for v in (r2.possession_epv_for_start, r2.possession_epv_for_end) if pd.notna(v)]
            rows_[r.Index] = {"peak_to_come": max([now] + later) - now,
                              "end_epv": (last_epv if r.kept else 0.0) - now,
                              "ends_in_shot": bool(r.shot), "seq_end": r.end, "seq_len": len(g_),
                              "actions_left": len(g_) - pos_ - 1}
    return pd.DataFrame.from_dict(rows_, orient="index")

def rho_beyond(df_, score, target):
    d_ = df_.dropna(subset=[score, target]); lv_ = np.log(d_.v_ball_loc.to_numpy())
    s_ = d_[score].to_numpy(float); o_ = d_[target].to_numpy(float)
    rs_ = s_ - np.polyval(np.polyfit(lv_, s_, 2), lv_); ro_ = o_ - np.polyval(np.polyfit(lv_, o_, 2), lv_)
    return -spearmanr(rs_, ro_).statistic

def shot_auc_gain(df_, score):
    d_ = df_.dropna(subset=[score, "ends_in_shot"]); y_ = d_.ends_in_shot.astype(int).to_numpy()
    lv_ = np.log(d_.v_ball_loc.to_numpy())[:, None]
    base_ = roc_auc_score(y_, LogisticRegression().fit(lv_, y_).predict_proba(lv_)[:, 1])
    X_ = np.column_stack([lv_[:, 0], d_[score]])
    return roc_auc_score(y_, LogisticRegression().fit(X_, y_).predict_proba(X_)[:, 1]) - base_

def rho_beyond_both(df_, score, target):
    d_ = df_.dropna(subset=[score, target, "actions_left"]); lv_ = np.log(d_.v_ball_loc.to_numpy())
    X_ = np.column_stack([np.ones(len(d_)), lv_, lv_ ** 2, np.log1p(d_.actions_left.to_numpy())])
    res = lambda v: v - X_ @ np.linalg.lstsq(X_, v, rcond=None)[0]
    return -spearmanr(res(d_[score].to_numpy(float)), res(d_[target].to_numpy(float))).statistic

PHASES = ["low_block", "medium_block", "high_block"]

def short_targets(pp_):
    tp = team_possessions(pp_); out = {}
    for s_, g_ in tp.groupby("seq"):
        g_ = g_.sort_values("frame_start"); n_ = len(g_)
        for pos_, r in enumerate(g_.itertuples()):
            now = r.possession_epv_for_end if pd.notna(r.possession_epv_for_end) else r.possession_epv_for_start
            if pd.isna(now):
                continue
            vals = [v for r2 in g_.iloc[pos_ + 1:pos_ + 3].itertuples() for v in (r2.possession_epv_for_start, r2.possession_epv_for_end) if pd.notna(v)]
            out[r.Index] = {"survives2": float(n_ - pos_ - 1 >= 2 or r.kept), "peak_next2": max([now] + vals) - now}
    return pd.DataFrame.from_dict(out, orient="index")

HOT = V_flat >= np.quantile(V_flat, 0.95)

def open_space_danger(pc, ball):
    """Open-space candidates: how valuable is the best space the attack can get the ball into?"""
    out = {}
    ahead = CELLS[:, 0] >= ball[0] - 5
    Vc = pc["v_ctx"].ravel()
    for pre, P in [("a", pc["p_any"].ravel()), ("p", pc["p_succ"].ravel())]:      # passes + carries / passes only
        top = np.sort((P * Vc)[ahead])[::-1]
        out[f"{pre}_maxPV"], out[f"{pre}_top20PV"], out[f"{pre}_top100PV"] = float(top[0]), float(top[:20].mean()), float(top[:100].mean())
        reach = ahead & (P >= 0.5)
        out[f"{pre}_openV50"] = float(Vc[reach].max()) if reach.any() else 0.0
        out[f"{pre}_hotOpen"] = float((V_flat[HOT] * P[HOT]).sum() / V_flat[HOT].sum())
    out["maxgain"], out["maxgain_pass"], out["v_ball_ctx"] = float(pc["gain"].max()), float(pc["gain_pass"].max()), float(pc["v_ball"])
    return out

def free_attacker_danger(st, ball, pc):
    """Free-attacker candidates: how dangerous is the most dangerous attacker the defence has left free?"""
    att = st[st.attacking & ~st.gk].reset_index(drop=True)
    tg = att.drop(index=int(np.argmin(np.linalg.norm(att[["x", "y"]].to_numpy() - ball, axis=1)))).reset_index(drop=True)
    idx_def = np.where((~st.attacking) & (~st.gk))[0]
    goal = np.array([HALF_L, 0.0]); out = {}
    for tag, ahead_s in [("now", 0.0), ("1s", 1.0)]:
        axy = tg[["x", "y"]].to_numpy() + ahead_s * tg[["vx", "vy"]].to_numpy()
        axy[:, 0] = np.clip(axy[:, 0], -HALF_L + 0.5, HALF_L - 0.5); axy[:, 1] = np.clip(axy[:, 1], -HALF_W + 0.5, HALF_W - 0.5)
        T_da = time_to_reach(st.iloc[idx_def], axy, pc["facing"][idx_def])
        r_, c_ = linear_sum_assignment(T_da)
        t_ball = np.linalg.norm(axy - ball, axis=1) / V_BALL
        gs = ((goal - axy[c_]) * (st.iloc[idx_def][["x", "y"]].to_numpy()[r_] - axy[c_])).sum(1) > 0
        cov = np.zeros(len(tg)); cov[c_] = sig(K_LOGIT * (t_ball[c_] + T_CONTROL - T_da[r_, c_])) * np.where(gs, 1.0, 0.5)
        k = grid_index(axy); vloc = value_at(axy); vctx = pc["v_ctx"].ravel()[k]; ps = pc["p_succ"].ravel()[k]
        out[f"free_loc_{tag}"] = float(np.max(vloc * (1 - cov)))
        out[f"free_ctx_{tag}"] = float(np.max(vctx * (1 - cov)))
        out[f"freesum_loc_{tag}"] = float(np.sum(vloc * (1 - cov)))
        out[f"recv_{tag}"] = float(np.max(ps * vctx))
        out[f"recvfree_{tag}"] = float(np.max(ps * vctx * (1 - cov)))
    return out

DANGER_NAMES = {
    "a_maxPV": "open space: highest P·V", "a_top20PV": "open space: top 20 cells P·V", "a_top100PV": "open space: top 100 cells P·V",
    "a_openV50": "open space: most valuable cell with P ≥ 0.5", "a_hotOpen": "open space: openness of the 5% most valuable cells",
    "p_maxPV": "open space: highest P·V, passes only", "maxgain": "open space: highest gain (threat available)",
    "free_loc_now": "free attacker: highest V_loc × uncovered, now", "free_loc_1s": "free attacker: highest V_loc × uncovered, 1 s ahead",
    "free_ctx_now": "free attacker: highest V_ctx × uncovered, now", "free_ctx_1s": "free attacker: highest V_ctx × uncovered, 1 s ahead",
    "freesum_loc_now": "free attackers: sum of V_loc × uncovered, now", "freesum_loc_1s": "free attackers: sum, 1 s ahead",
    "recv_now": "attacker: highest P_succ·V_ctx, now", "recv_1s": "attacker: highest P_succ·V_ctx, 1 s ahead",
    "recvfree_now": "free attacker: highest P_succ·V_ctx × uncovered, now", "recvfree_1s": "free attacker: highest P_succ·V_ctx × uncovered, 1 s ahead",
    "low_integrity": "(low integrity)", "low_old_I": "(low old tile score)"}

up = lambda df_, s_, t_: -rho_beyond(df_, s_, t_)

def free_attacker_who(st, ball, pc):
    """Name of the attacker behind the danger score (V_ctx × uncovered, 1 s ahead)."""
    att = st[st.attacking & ~st.gk].reset_index(drop=True)
    tg = att.drop(index=int(np.argmin(np.linalg.norm(att[["x", "y"]].to_numpy() - ball, axis=1)))).reset_index(drop=True)
    idx_def = np.where((~st.attacking) & (~st.gk))[0]
    axy = tg[["x", "y"]].to_numpy() + tg[["vx", "vy"]].to_numpy()
    axy[:, 0] = np.clip(axy[:, 0], -HALF_L + 0.5, HALF_L - 0.5); axy[:, 1] = np.clip(axy[:, 1], -HALF_W + 0.5, HALF_W - 0.5)
    T_da = time_to_reach(st.iloc[idx_def], axy, pc["facing"][idx_def]); r_, c_ = linear_sum_assignment(T_da)
    gs = ((np.array([HALF_L, 0.0]) - axy[c_]) * (st.iloc[idx_def][["x", "y"]].to_numpy()[r_] - axy[c_])).sum(1) > 0
    cov = np.zeros(len(tg)); cov[c_] = sig(K_LOGIT * (np.linalg.norm(axy[c_] - ball, axis=1) / V_BALL + T_CONTROL - T_da[r_, c_])) * np.where(gs, 1.0, 0.5)
    return tg.name.iloc[int(np.argmax(pc["v_ctx"].ravel()[grid_index(axy)] * (1 - cov)))]

REGAIN_TYPES = {"recovery", "pass_interception"}

def recovery_targets(pp_):
    """For every player possession: who has the ball next, how, and how soon after its release."""
    p_ = pp_.sort_values("frame_start"); out = {}
    fs_, fe_, tm_, stt_, per_ = (p_[c].to_numpy() for c in ["frame_start", "frame_end", "team_id", "start_type", "period"])
    for k in range(len(p_)):
        j = k + 1
        while j < len(p_) and tm_[j] == tm_[k] and per_[j] == per_[k]:
            j += 1
        if j >= len(p_) or per_[j] != per_[k]:
            continue
        out[p_.index[k]] = {"regain": float(stt_[j] in REGAIN_TYPES), "t_change": max((fs_[j] - fe_[k]) / 10.0, 0.0),
                            "actions_before": j - k - 1}
    return pd.DataFrame.from_dict(out, orient="index")

def short_targets_n(pp_, n):
    """Peak EPV over the next n actions, and whether the possession survives them (8c's short_targets, any n)."""
    tp = team_possessions(pp_); out = {}
    for s_, g_ in tp.groupby("seq"):
        g_ = g_.sort_values("frame_start"); m_ = len(g_)
        for pos_, r in enumerate(g_.itertuples()):
            now = r.possession_epv_for_end if pd.notna(r.possession_epv_for_end) else r.possession_epv_for_start
            if pd.isna(now):
                continue
            vals = [v for r2 in g_.iloc[pos_ + 1:pos_ + 1 + n].itertuples() for v in (r2.possession_epv_for_start, r2.possession_epv_for_end) if pd.notna(v)]
            out[r.Index] = {f"survives{n}": float(m_ - pos_ - 1 >= n or r.kept), f"peak_next{n}": max([now] + vals) - now}
    return pd.DataFrame.from_dict(out, orient="index")

X_loc = lambda d_, cols_: np.column_stack([np.log(d_.v_ball_loc), np.log(d_.v_ball_loc) ** 2] + [d_[c_] for c_ in cols_])

def c_index(time_, event_, score_):
    """Harrell's C: of comparable pairs, the share where the higher score was regained sooner."""
    o_ = np.argsort(time_); t_, e_, s_ = time_[o_], event_[o_], score_[o_]; num_ = den_ = 0.0
    for i in np.where(e_)[0]:
        later_ = t_ > t_[i]; den_ += later_.sum(); num_ += (s_[i] > s_[later_]).sum() + 0.5 * (s_[i] == s_[later_]).sum()
    return num_ / den_

TS_RECV = np.arange(0.0, 3.01, 0.1)

def _cover(st, idx_def, facing, pts, t_ball):
    """Coverage of each point by the defender assigned to it (as in free_attacker_danger)."""
    T_da = time_to_reach(st.iloc[idx_def], pts, facing[idx_def]); r_, c_ = linear_sum_assignment(T_da)
    gs = ((np.array([HALF_L, 0.0]) - pts[c_]) * (st.iloc[idx_def][["x", "y"]].to_numpy()[r_] - pts[c_])).sum(1) > 0
    cov = np.zeros(len(pts)); cov[c_] = sig(K_LOGIT * (t_ball[c_] + T_CONTROL - T_da[r_, c_])) * np.where(gs, 1.0, 0.5)
    return cov

def _clip(p_):
    p_ = p_.copy(); p_[:, 0] = np.clip(p_[:, 0], -HALF_L + 0.5, HALF_L - 0.5); p_[:, 1] = np.clip(p_[:, 1], -HALF_W + 0.5, HALF_W - 0.5)
    return p_

def danger_ext(st, ball, pc):
    """8f candidates: 1/2/3 s ahead (most dangerous, top two, second), receiving spot, receiving spot × open lane."""
    att = st[st.attacking & ~st.gk].reset_index(drop=True)
    tg = att.drop(index=int(np.argmin(np.linalg.norm(att[["x", "y"]].to_numpy() - ball, axis=1)))).reset_index(drop=True)
    idx_def = np.where((~st.attacking) & (~st.gk))[0]; f_ = pc["facing"]
    vctx, ps = pc["v_ctx"].ravel(), pc["p_succ"].ravel()
    p0, v0 = tg[["x", "y"]].to_numpy(), tg[["vx", "vy"]].to_numpy(); out = {}
    for tag, dt in [("1s", 1.0), ("2s", 2.0), ("3s", 3.0)]:
        pts = _clip(p0 + dt * v0); tb = np.linalg.norm(pts - ball, axis=1) / V_BALL
        srt = np.sort(vctx[grid_index(pts)] * (1 - _cover(st, idx_def, f_, pts, tb)))[::-1]
        out[f"free_ctx_{tag}"], out[f"free_top2_{tag}"] = float(srt[0]), float(srt[:2].sum())
        out[f"free_2nd_{tag}"] = float(srt[1]) if len(srt) > 1 else 0.0
    path = p0[:, None, :] + TS_RECV[None, :, None] * v0[:, None, :]              # each attacker's run, 0–3 s
    ok = np.linalg.norm(path - ball, axis=2) / V_BALL <= TS_RECV[None, :]        # a ground pass can meet them there
    ti = np.where(ok.any(1), ok.argmax(1), len(TS_RECV) - 1)
    pts = _clip(path[np.arange(len(tg)), ti]); cov = _cover(st, idx_def, f_, pts, TS_RECV[ti]); k = grid_index(pts)
    out["free_recv"] = float(np.max(vctx[k] * (1 - cov)))
    out["free_recv_lane"] = float(np.max(vctx[k] * (1 - cov) * ps[k]))
    return out

EXT_NAMES = {"free_ctx_1s": "most dangerous free attacker, 1 s ahead (8d)", "free_ctx_2s": "… 2 s ahead", "free_ctx_3s": "… 3 s ahead",
             "free_top2_1s": "top two free attackers, 1 s ahead", "free_top2_2s": "top two, 2 s ahead", "free_top2_3s": "top two, 3 s ahead",
             "free_2nd_1s": "second free attacker alone, 1 s ahead", "free_recv": "most dangerous at their receiving spot",
             "free_recv_lane": "receiving spot × open lane (P_succ)"}

# ---------------------------------------------------------------- danger attribution (one defender moved at a time)
# ---- Attribution engine: v3 integrity and D3 with one defender moved (cached everyone-else terms) ----
from scipy.optimize import linear_sum_assignment as _lsa
LOOKBACK_S = 1.0
FRAMES_PER_S = 10

class Moment:
    """Everything about one moment that doesn't change when a single outfield defender moves."""
    def __init__(self, st, ball, carrier_id):
        self.st, self.ball = st.reset_index(drop=True), np.asarray(ball, float)
        st = self.st
        self.f = facing_from_motion(st, self.ball)
        self.T = time_to_reach(st, CELLS, self.f)                          # players × cells
        self.att = st.attacking.to_numpy(); self.gk = st.gk.to_numpy()
        self.def_rows = np.where(~self.att)[0]                              # all defenders, GK included (as in the model)
        self.movable = np.where(~self.att & ~self.gk)[0]                    # outfield defenders
        self.Z = np.where(CELLS[:, 0] >= self.ball[0] - 5)[0]               # integrity zone
        self.wZ = V_flat[self.Z]
        b = self.ball; cz = CELLS[self.Z]
        self.t_ball = np.linalg.norm(cz - b, axis=1) / V_BALL
        self.t_att_eff = np.maximum(self.T[self.att][:, self.Z].min(0), self.t_ball) + TIE_BREAK * self.T[self.att][:, self.Z].min(0)
        fr = np.linspace(0.15, 0.9, 8)
        pts = b[None, None, :] + fr[None, :, None] * (cz[:, None, :] - b[None, None, :])
        self.path_k = grid_index(pts)                                       # zone cells × 8
        self.t_ball_pts = np.linalg.norm(pts - b, axis=2) / V_BALL
        self.far = np.linalg.norm(pts - b, axis=2) > 2.0
        dist = np.linalg.norm(cz - b, axis=1)
        self.t_loft = dist / V_LOFT + T_HANG; self.loft_ok = dist > LOFT_MIN_DIST
        Tatt_all = self.T[self.att].min(0)
        self.t_att_loft = np.maximum(Tatt_all[self.Z], self.t_loft) + TIE_BREAK * Tatt_all[self.Z]
        # carries: the carrier's path to each zone cell, and every defender's hazard term along it
        self.car = None
        rows = np.where((st.player_id == carrier_id).to_numpy())[0] if carrier_id is not None else []
        if CARRY is not None and len(rows):
            r = rows[0]; frc = np.array(CARRY["fracs"]); xy = st[["x", "y"]].to_numpy()
            cp = xy[r][None, None, :] + frc[None, :, None] * (cz[:, None, :] - xy[r][None, None, :])
            tc = carrier_time(st, r, cp); hz = CARRY["hazard"]
            self.car = dict(k=grid_index(cp), tc=tc, dtc=np.diff(tc, axis=1).clip(0), reach=tc[:, -1] <= CARRY["max_duration_s"],
                            hk=np.pi / (np.sqrt(3) * hz["SIGMA"]), hz=hz)
            terms = self._haz_terms(self.T[self.def_rows][:, self.car["k"]])  # defenders × zone × 11
            self.haz_total = terms.sum(0); self.haz_own = dict(zip(self.def_rows, terms))
        Tdef = self.T[self.def_rows]
        self.tdef_excl = {}                                                 # earliest arrival among the OTHER defenders
        for j, d in enumerate(self.def_rows):
            if d in self.movable:
                self.tdef_excl[d] = np.delete(Tdef, j, axis=0).min(0)
        self.I0, self.pany0 = self.integrity_with(None, None)

    def _haz_terms(self, t_def_pts):
        c = self.car; hz = c["hz"]
        return hz["RATE"] * sig(c["hk"] * (hz["MARGIN"] - (t_def_pts + CARRY["def_delay"] - c["tc"][None])))

    def integrity_with(self, d, T_new):
        """Integrity with defender row d's arrival times replaced by T_new (candidates × cells); d=None: as is."""
        if d is None:
            tdef = self.T[self.def_rows].min(0)[None]; hz_sum = self.haz_total[None] if self.car else None
        else:
            tdef = np.minimum(self.tdef_excl[d][None], T_new)
            if self.car:
                hz_sum = self.haz_total[None] - self.haz_own[d][None] + self._haz_terms(T_new[:, self.car["k"]])
        tz = tdef[:, self.Z]
        p_att = sig(K_LOGIT * ((np.maximum(tz, self.t_ball) + TIE_BREAK * tz) - self.t_att_eff))
        p_int = (sig(K_LOGIT * (self.t_ball_pts[None] - tdef[:, self.path_k])) * self.far[None]).max(2)
        p_ground = (1 - p_int) * p_att
        p_loft = np.where(self.loft_ok, LOFT_CONTROL * sig(K_LOGIT * ((np.maximum(tz, self.t_loft) + TIE_BREAK * tz) - self.t_att_loft)), 0.0)
        p_any = np.maximum(p_ground, p_loft)
        if self.car:
            lam = self.car["hz"]["BASE"] + hz_sum
            seg = 0.5 * (lam[..., 1:] + lam[..., :-1]) * self.car["dtc"][None]
            p_any = np.maximum(p_any, np.where(self.car["reach"][None], np.exp(-seg.sum(2)), 0.0))
        I = (self.wZ[None] * (1 - p_any)).sum(1) / self.wZ.sum()
        return (I[0], p_any[0]) if d is None else (I, p_any)

    def danger3(self, d=None, pos=None):
        """D3 (top two free attackers, 3 s ahead), optionally with defender row d at pos."""
        st = self.st
        if d is not None:
            st = st.copy(); st.loc[d, ["x", "y"]] = pos
        att = st[st.attacking & ~st.gk].reset_index(drop=True)
        tg = att.drop(index=int(np.argmin(np.linalg.norm(att[["x", "y"]].to_numpy() - self.ball, axis=1)))).reset_index(drop=True)
        idx_def = np.where((~st.attacking) & (~st.gk))[0]
        pts = tg[["x", "y"]].to_numpy() + 3.0 * tg[["vx", "vy"]].to_numpy()
        pts[:, 0] = np.clip(pts[:, 0], -HALF_L + 0.5, HALF_L - 0.5); pts[:, 1] = np.clip(pts[:, 1], -HALF_W + 0.5, HALF_W - 0.5)
        T_da = time_to_reach(st.iloc[idx_def], pts, self.f[idx_def]); r_, c_ = _lsa(T_da)
        gs = ((np.array([HALF_L, 0.0]) - pts[c_]) * (st.iloc[idx_def][["x", "y"]].to_numpy()[r_] - pts[c_])).sum(1) > 0
        tb = np.linalg.norm(pts - self.ball, axis=1) / V_BALL
        cov = np.zeros(len(pts)); cov[c_] = sig(K_LOGIT * (tb[c_] + T_CONTROL - T_da[r_, c_])) * np.where(gs, 1.0, 0.5)
        cc = CELLS[grid_index(pts)]                                         # value at the attackers' cells, this defence
        vctx = context_value(st, cc, time_to_reach(st, cc, self.f))
        srt = np.sort(vctx * (1 - cov))[::-1]
        return float(srt[:2].sum())

    def T_for(self, d, pos):
        """Arrival times of defender row d placed at each of pos (candidates × 2), same velocity and facing."""
        row = self.st.iloc[[d]]
        p = pos[:, None, :] + row[["vx", "vy"]].to_numpy()[None] * T_REACT            # (C,1,2) reaction-projected
        vmax = PHYS.loc[row.player_id, "vmax"].to_numpy()[0]; amax = PHYS.loc[row.player_id, "amax"].to_numpy()[0] * ACC_SCALE
        diff = CELLS[None] - p; dd = np.linalg.norm(diff, axis=2); d_acc = vmax ** 2 / (2 * amax)
        t = T_REACT + np.where(dd < d_acc, np.sqrt(2 * dd / amax), vmax / amax + (dd - d_acc) / vmax)
        fdir = self.f[d] / (np.linalg.norm(self.f[d]) + 1e-9); u = diff / (dd[..., None] + 1e-9)
        return t + np.where(dd > 1.0, np.arccos(np.clip((u * fdir).sum(2), -1, 1)) / OMEGA, 0.0)


def reachable_spots(prev_row, actual_xy, lookback=LOOKBACK_S, n_across=5, around=None):
    """Spots a defender could reach in `lookback` s from their position and velocity at the look-back frame:
    momentum carries them to p0 + v0·t, and their maximum acceleration lets them end up anywhere within ½·a·t² of that,
    never further from p0 than top speed × t. About n_across spots across the disc."""
    pid = prev_row.player_id.iloc[0]
    vmax = PHYS.loc[pid, "vmax"]; amax = PHYS.loc[pid, "amax"] * ACC_SCALE
    p0 = prev_row[["x", "y"]].to_numpy()[0]; v0 = prev_row[["vx", "vy"]].to_numpy()[0]
    c = p0 + v0 * lookback; r = 0.5 * amax * lookback ** 2; step = max(2 * r / n_across, 0.1)
    if around is None:                                       # coarse grid over the whole disc
        gx, gy = np.meshgrid(np.arange(-r, r + 1e-9, step), np.arange(-r, r + 1e-9, step))
        pts = c + np.column_stack([gx.ravel(), gy.ravel()])
    else:                                                    # finer grid around given spots
        h = step / 3; o = np.array([(i * h, j * h) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j])
        pts = (np.asarray(around)[:, None, :] + o[None]).reshape(-1, 2)
    ok = (np.linalg.norm(pts - c, axis=1) <= r + 1e-9) & (np.linalg.norm(pts - p0, axis=1) <= vmax * lookback)
    ok &= (np.abs(pts[:, 0]) <= HALF_L - 0.5) & (np.abs(pts[:, 1]) <= HALF_W - 0.5)
    return np.vstack([actual_xy[None], pts[ok]])            # row 0 = where they actually are

def attribute_moment(m, st_prev, lookback=LOOKBACK_S, with_danger_drop=True):
    """Per outfield defender: missed integrity (best reachable gain with D3 not rising), and the D3 drop they could make."""
    fd = FastDanger(m); D0 = fd(); rows = []
    for d in m.movable:
        pid = m.st.player_id.iloc[d]; actual = m.st.loc[d, ["x", "y"]].to_numpy(float)
        out = {"player_id": int(pid), "x": actual[0], "y": actual[1], "I0": m.I0, "D0": D0}
        prev = st_prev[st_prev.player_id == pid] if st_prev is not None else []
        if not len(prev):
            rows.append({**out, "n_spots": 0}); continue
        cand = reachable_spots(prev, actual, lookback)
        I_c = m.integrity_with(d, m.T_for(d, cand))[0]
        top = cand[np.argsort(-I_c)[:3]]                     # refine around the three best spots
        fine = reachable_spots(prev, actual, lookback, around=top)[1:]
        if len(fine):
            cand = np.vstack([cand, fine]); I_c = np.concatenate([I_c, m.integrity_with(d, m.T_for(d, fine))[0]])
        order = np.argsort(-I_c); best = 0; D_best = D0
        for c in order:                                     # best integrity among spots where D3 doesn't rise
            if I_c[c] <= I_c[0] + 1e-12:
                break
            Dc = fd(d, cand[c])
            if Dc <= D0 + 1e-9:
                best, D_best = c, Dc; break
        out.update(n_spots=len(cand), missed_I=float(I_c[best] - I_c[0]), best_x=cand[best, 0], best_y=cand[best, 1],
                   D_at_best=D_best, missed_I_free=float(I_c.max() - I_c[0]))
        if with_danger_drop:
            coarse = cand[::max(1, len(cand) // 12)]          # about a dozen spots across the disc
            out["missed_D"] = float(max(0.0, D0 - min(fd(d, p) for p in coarse)))
        rows.append(out)
    return rows

def _arrive_np(xy, vel, vmax, amax, facing, targets):
    """time_to_reach for arrays: players (n,2) → targets (k,2)."""
    p_r = xy + vel * T_REACT
    diff = targets[None] - p_r[:, None]; d = np.linalg.norm(diff, axis=2)
    vmax = vmax[:, None]; amax = amax[:, None] * ACC_SCALE; d_acc = vmax ** 2 / (2 * amax)
    t = T_REACT + np.where(d < d_acc, np.sqrt(2 * d / amax), vmax / amax + (d - d_acc) / vmax)
    f = facing / (np.linalg.norm(facing, axis=1, keepdims=True) + 1e-9); u = diff / (d[..., None] + 1e-9)
    return t + np.where(d > 1.0, np.arccos(np.clip((u * f[:, None]).sum(2), -1, 1)) / OMEGA, 0.0)

class FastDanger:
    """D3 for one moment with any one outfield defender moved: arrays precomputed, same numbers as Moment.danger3."""
    def __init__(self, m):
        st = m.st; self.m = m
        att = st[st.attacking & ~st.gk]
        ai = att.index.to_numpy()
        near = ai[int(np.argmin(np.linalg.norm(att[["x", "y"]].to_numpy() - m.ball, axis=1)))]
        tg = np.array([i for i in ai if i != near])
        pts = st.loc[tg, ["x", "y"]].to_numpy() + 3.0 * st.loc[tg, ["vx", "vy"]].to_numpy()
        pts[:, 0] = np.clip(pts[:, 0], -HALF_L + 0.5, HALF_L - 0.5); pts[:, 1] = np.clip(pts[:, 1], -HALF_W + 0.5, HALF_W - 0.5)
        self.pts = pts; self.cc = CELLS[grid_index(pts)]
        self.tb = np.linalg.norm(pts - m.ball, axis=1) / V_BALL
        self.out_def = np.where((~st.attacking) & (~st.gk))[0]          # outfield defenders, in st order
        self.all_def = np.where(~st.attacking)[0]                       # all defenders (context value)
        xy = st[["x", "y"]].to_numpy(float); vel = st[["vx", "vy"]].to_numpy(float)
        self.xy, self.vel = xy, vel
        self.vmax = PHYS.loc[st.player_id, "vmax"].to_numpy(float); self.amax = PHYS.loc[st.player_id, "amax"].to_numpy(float)
        self.T_pts = _arrive_np(xy, vel, self.vmax, self.amax, m.f, pts)   # players × attackers' spots
        self.T_cc = _arrive_np(xy, vel, self.vmax, self.amax, m.f, self.cc)
        self.base_v = value_at(self.cc)

    def _ctx(self, dxy, T_def_cc):
        if VALUE_MODEL is None:
            return self.base_v
        vm = VALUE_MODEL; pts = self.cc
        pressure = np.clip(T_def_cc.min(0), 0, vm["pressure_cap_s"])
        nearest = np.log1p(np.clip(np.linalg.norm(pts[None] - dxy[:, None], axis=2).min(0), 0, vm["nearest_cap_m"]))
        goal = np.array([HALF_L, 0.0]); to_goal = goal - pts; to_def = dxy[:, None, :] - pts[None, :, :]
        cosang = (to_def * to_goal[None]).sum(2) / (np.linalg.norm(to_def, axis=2) * np.linalg.norm(to_goal, axis=1)[None] + 1e-9)
        closer = np.linalg.norm(dxy - goal, axis=1)[:, None] < np.linalg.norm(to_goal, axis=1)[None]
        ahead = ((cosang > np.cos(np.radians(vm["cone_deg"]))) & closer).sum(0)
        F = np.column_stack([pressure, nearest, ahead]); close = np.exp(-np.linalg.norm(to_goal, axis=1) / vm["near_goal_scale_m"])
        X = np.column_stack([F, F * close[:, None]])
        return self.base_v * np.exp(vm["intercept"] + X @ np.array(list(vm["coef"].values())))

    def __call__(self, d=None, pos=None):
        xy = self.xy.copy(); T_pts = self.T_pts.copy(); T_cc = self.T_cc.copy()
        if d is not None:
            xy[d] = pos; one = lambda tg: _arrive_np(xy[[d]], self.vel[[d]], self.vmax[[d]], self.amax[[d]], self.m.f[[d]], tg)[0]
            T_pts[d] = one(self.pts); T_cc[d] = one(self.cc)
        od = self.out_def; T_da = T_pts[od]; r_, c_ = _lsa(T_da)
        gs = ((np.array([HALF_L, 0.0]) - self.pts[c_]) * (xy[od][r_] - self.pts[c_])).sum(1) > 0
        cov = np.zeros(len(self.pts)); cov[c_] = sig(K_LOGIT * (self.tb[c_] + T_CONTROL - T_da[r_, c_])) * np.where(gs, 1.0, 0.5)
        v = self._ctx(xy[self.all_def], T_cc[self.all_def])
        srt = np.sort(v * (1 - cov))[::-1]
        return float(srt[:2].sum())

def _fd_contribs(self, d=None, pos=None, joint=None):
    """Per-runner V × (1 − covered) at 3 s, for defender d at pos (or several: joint = [(d, pos), ...])."""
    xy = self.xy.copy(); T_pts = self.T_pts.copy(); T_cc = self.T_cc.copy()
    moves = joint if joint is not None else ([(d, pos)] if d is not None else [])
    for dd, pp_ in moves:
        xy[dd] = pp_
        one = lambda tg: _arrive_np(xy[[dd]], self.vel[[dd]], self.vmax[[dd]], self.amax[[dd]], self.m.f[[dd]], tg)[0]
        T_pts[dd] = one(self.pts); T_cc[dd] = one(self.cc)
    od = self.out_def; T_da = T_pts[od]; r_, c_ = _lsa(T_da)
    gs = ((np.array([HALF_L, 0.0]) - self.pts[c_]) * (xy[od][r_] - self.pts[c_])).sum(1) > 0
    cov = np.zeros(len(self.pts)); cov[c_] = sig(K_LOGIT * (self.tb[c_] + T_CONTROL - T_da[r_, c_])) * np.where(gs, 1.0, 0.5)
    assigned = np.full(len(self.pts), -1); assigned[c_] = od[r_]
    return self._ctx(xy[self.all_def], T_cc[self.all_def]) * (1 - cov), assigned
FastDanger.contribs = _fd_contribs
_fd_init = FastDanger.__init__
def _fd_init2(self, m):
    _fd_init(self, m)
    st = m.st; att = st[st.attacking & ~st.gk]; ai = att.index.to_numpy()
    near = ai[int(np.argmin(np.linalg.norm(att[["x", "y"]].to_numpy() - m.ball, axis=1)))]
    self.tg_ids = st.player_id.to_numpy()[[i for i in ai if i != near]]
FastDanger.__init__ = _fd_init2
