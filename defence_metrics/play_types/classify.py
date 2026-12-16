"""Classify open-play attacking patterns: a Python port of `classifyPatterns` (the viewer's pattern catalogue, JS).
Rules follow the JS line for line; each pattern occurrence becomes one row, measured from its
first frame to its last. Actions belonging to no pattern are kept as the 'other' baseline."""
import glob
import numpy as np, pandas as pd

from ..config import DATA as _DATA
DATA = str(_DATA / "matches")
LABELS = ["off_ball_run", "overlap", "underlap", "line_breaking_pass", "direct_long_pass",
          "defender_beating_carry", "cutback", "one_two", "third_man_run"]
JS_TYPE = {"behind": "off_ball_run", "overlap": "overlap", "underlap": "underlap", "line-pass": "line_breaking_pass",
           "direct-long-pass": "direct_long_pass", "carry": "defender_beating_carry", "cutback": "cutback",
           "one-two": "one_two", "third-man": "third_man_run"}
KIND = {"off_ball_run": "run", "overlap": "run", "underlap": "run", "line_breaking_pass": "pass", "direct_long_pass": "pass",
        "defender_beating_carry": "carry", "cutback": "pattern", "one_two": "pattern", "third_man_run": "pattern"}
FORWARDS = {"CF", "LF", "RF", "LW", "RW", "LM", "RM"}

def _id(x):
    if pd.isna(x): return None
    s = str(x); return s[:-2] if s.endswith(".0") else s

def yes(v): return str(v) == "True"
def num(v):
    try: return float(v)
    except (TypeError, ValueError): return np.nan

def load_match(mid):
    base = f"{DATA}/{mid}/{mid}"
    e = pd.read_csv(base + "_dynamic_events.csv", low_memory=False)
    for c in [c for c in e.columns if c == "event_id" or (c.endswith("_event_id") and "type" not in c)
              or c in ("player_id", "player_targeted_id", "player_in_possession_id", "team_id")]:
        e[c] = e[c].map(_id)
    ph = pd.read_csv(base + "_phases_of_play.csv")
    bounds = {int(p): (g.frame_start.min(), g.frame_end.max()) for p, g in ph.groupby("period")}
    e = e.copy(); e["match"] = int(mid)
    return e, bounds

def load_events():
    return pd.concat([load_match(f.split("/")[-2])[0] for f in sorted(glob.glob(f"{DATA}/*/*_dynamic_events.csv"))], ignore_index=True)

# ---------- helpers mirroring the JS ----------
start = lambda r: num(r["frame_start"]); end = lambda r: num(r["frame_end"])
advance = lambda r: num(r["x_end"]) - num(r["x_start"])
def option(r): return any(yes(r.get(k)) for k in ("predicted_passing_option", "passing_option_at_start", "targeted", "received"))
def forward_pass(r):
    tx = r.get("player_targeted_x_reception")
    tx = num(tx) if pd.notna(tx) and str(tx) != "" else num(r.get("player_targeted_x_pass"))
    return tx > num(r["x_end"])
def direct_long_pass(r):
    third = r["third_end"] if pd.notna(r["third_end"]) and r["third_end"] != "" else r["third_start"]
    if r["end_type"] != "pass" or third != "defensive_third" or not r["player_targeted_id"] or r["player_targeted_position"] not in FORWARDS:
        return False
    dx = num(r["player_targeted_x_pass"]) - num(r["x_end"]); dy = num(r["player_targeted_y_pass"]) - num(r["y_end"])
    return dx > 0 and abs(dy) <= dx and np.hypot(dx, dy) >= 30          # 45 degrees either side of the attacking axis
breaks_line = lambda r: forward_pass(r) and r["furthest_line_break_type"] == "through"
def same_attack(a, b):
    return a is not None and b is not None and a["period"] == b["period"] and a["team_id"] == b["team_id"] and a["phase_index"] == b["phase_index"]
def completed_pass(a, b):
    return (same_attack(a, b) and a["end_type"] == "pass" and a["pass_outcome"] == "successful"
            and a["player_targeted_id"] == b["player_id"] and start(b) >= end(a) and start(b) - end(a) <= 50)

def classify_patterns(events, bounds, match):
    rows = events[events.team_in_possession_phase_type != "set_play"]
    possessions = [r for _, r in rows[rows.event_type == "player_possession"].sort_values("frame_start", kind="stable").iterrows()]
    runs = [r for _, r in rows[rows.event_type == "off_ball_run"].sort_values("frame_start", kind="stable").iterrows()]
    by_possession, runs_by_player, cutbacks, clips = {}, {}, {}, []

    def add(typ, r, first, last, players, **extra):
        period = int(r["period"]); window = bounds.get(period)
        clip_start = first - 10; clip_end = clip_start + 149                  # 15 s clips starting 1 s before the pattern
        if not window or clip_start < window[0] or clip_end > window[1] or not (first <= last <= clip_end):
            return
        clips.append(dict(match=match, js_type=typ, label=JS_TYPE[typ], event_id=r["event_id"], period=period, team_id=r["team_id"],
                          team_shortname=r["team_shortname"], time=r["time_start"], frame_a=first, frame_b=last,
                          players=[p for p in dict.fromkeys(players) if p], **extra))

    for _, r in rows.iterrows():
        key = r["associated_player_possession_event_id"]
        if r["event_type"] == "on_ball_engagement":
            by_possession.setdefault(key, []).append(r)
        if r["event_type"] != "passing_option" or not option(r):
            continue
        # an option for a low ball pulled back from a wide, advanced carrier
        x, y = num(r["player_in_possession_x_start"]), num(r["player_in_possession_y_start"])
        rx, ry = num(r["x_start"]), num(r["y_start"])
        if not (x >= 40 and abs(y) >= 8 and rx >= 32 and rx <= x - 2 and abs(ry) <= 13 and abs(ry) < abs(y)):
            continue
        cutbacks.setdefault(key, []).append(r)
    for key, options in cutbacks.items():
        options.sort(key=start)
        groups = []
        for r in options:
            if groups and start(r) - start(groups[-1][0]) <= 10: groups[-1].append(r)
            else: groups.append([r])
        for g in groups:
            first = g[0]
            add("cutback", first, start(first), max(end(o) for o in g),
                [first["player_in_possession_id"], first["player_id"]] + [o["player_id"] for o in g[1:]],
                carrier_possession=key, option_players=[o["player_id"] for o in g])

    for run in runs:
        runs_by_player.setdefault((run["period"], run["player_id"]), []).append(run)
        if not run["player_in_possession_id"] or run["player_in_possession_id"] == run["player_id"] or not option(run):
            continue
        kind = run["event_subtype"]
        if kind in ("overlap", "underlap"):
            add(kind, run, start(run), end(run), [run["player_id"]], received=yes(run["received"]))
        elif kind == "behind" and advance(run) > 0 and (yes(run["break_defensive_line"]) or (
                num(run["x_start"]) <= num(run["last_defensive_line_x_start"]) and num(run["x_end"]) > num(run["last_defensive_line_x_end"]))):
            add("behind", run, start(run), end(run), [run["player_id"]], received=yes(run["received"]))

    for i, a in enumerate(possessions):
        b = possessions[i + 1] if i + 1 < len(possessions) else None
        c = possessions[i + 2] if i + 2 < len(possessions) else None
        eng = by_possession.get(a["event_id"], [])
        if yes(a["carry"]) and advance(a) > 0 and any(num(g["interplayer_distance_min"]) <= 3
                                                        and (yes(g["beaten_by_possession"]) or yes(g["beaten_by_movement"])) for g in eng):
            add("carry", a, start(a), end(a), [a["player_id"]], completed=a["end_type"] != "possession_loss")
        if direct_long_pass(a):
            ok = b is not None and b["period"] == a["period"] and start(b) >= end(a) and start(b) - end(a) <= 50
            add("direct-long-pass", a, end(a), start(b) if ok else end(a) + 10, [a["player_id"], a["player_targeted_id"]],
                completed=a["pass_outcome"] == "successful")
        if not completed_pass(a, b):
            continue
        if breaks_line(a):
            add("line-pass", a, end(a), start(b), [a["player_id"], b["player_id"]])
        if not completed_pass(b, c) or end(b) - start(b) > 30:
            continue
        if a["player_id"] == c["player_id"]:
            cand = [r for r in runs_by_player.get((a["period"], a["player_id"]), []) if same_attack(a, r) and yes(r["give_and_go"])
                    and start(r) >= end(a) - 5 and start(r) <= end(b) and end(r) >= start(c) - 20]
            if cand and num(c["x_start"]) > num(a["x_end"]):
                add("one-two", a, end(a), start(c), [a["player_id"], b["player_id"]])
        elif a["player_id"] != b["player_id"] and b["player_id"] != c["player_id"]:
            cand = [r for r in runs_by_player.get((a["period"], c["player_id"]), []) if same_attack(a, r)
                    and start(r) < start(b) and end(r) >= start(c) - 20]
            if cand:
                run = cand[-1]
                add("third-man", a, min(start(run), end(a)), start(c), [a["player_id"], b["player_id"], c["player_id"]])
    return sorted(clips, key=lambda k: k["frame_a"])

def classify():
    allrows, others = [], []
    for f in sorted(glob.glob(f"{DATA}/*/*_dynamic_events.csv")):
        mid = f.split("/")[-2]; e, bounds = load_match(mid)
        clips = pd.DataFrame(classify_patterns(e, bounds, int(mid)))
        ev = e[e.team_in_possession_phase_type != "set_play"]
        pp = ev[ev.event_type == "player_possession"].sort_values("frame_start").copy()
        pp["next_start"], pp["next_team"] = pp.frame_start.shift(-1), pp.team_id.shift(-1)
        info = ev.drop_duplicates("event_id").set_index("event_id")
        # actions used by any pattern are excluded from the baseline
        used = set(clips.event_id) if len(clips) else set()
        if len(clips) and "carrier_possession" in clips:
            used |= set(clips.carrier_possession.dropna())
        for col in ["player_id", "player_name", "player_position", "minute_start", "x_start", "y_start", "attacking_side",
                    "team_in_possession_phase_type", "lead_to_shot", "frame_end"]:
            if len(clips): clips[col] = clips.event_id.map(info[col])
        if len(clips):
            clips["kind"] = clips.label.map(KIND)
            clips["completed"] = np.select([clips.label.isin(["off_ball_run", "overlap", "underlap"]),
                                            clips.label.isin(["defender_beating_carry", "direct_long_pass"])],
                                           [clips.get("received", False).fillna(False), clips.get("completed", True).fillna(True)], True)
            # cutback: did the carrier play the ball to one of the options?
            cb = clips.label == "cutback"
            if cb.any():
                cp = pp.set_index("event_id")
                def played(r):
                    if r.carrier_possession not in cp.index: return False
                    p = cp.loc[r.carrier_possession]
                    return p.end_type == "pass" and p.pass_outcome == "successful" and p.player_targeted_id in r.option_players
                clips.loc[cb, "completed"] = clips[cb].apply(played, axis=1)
            allrows.append(clips)
        P = pp[(pp.end_type == "pass") & ~pp.event_id.isin(used)]
        ok = (P.pass_outcome == "successful") & (P.next_team == P.team_id)
        C = pp[(pp.carry.astype(str) == "True") & ~pp.event_id.isin(used)]
        R = ev[(ev.event_type == "off_ball_run") & ~ev.event_id.isin(used)]
        for d, kind, fa, fb, comp in [(P, "pass", P.frame_end, P.next_start.where(ok), ok),
                                      (C, "carry", C.frame_start, C.frame_end, C.end_type != "possession_loss"),
                                      (R, "run", R.frame_start, R.frame_end, R.received.astype(str) == "True")]:
            o = d[["match", "event_id", "period", "team_id", "team_shortname", "player_id", "player_name", "player_position", "minute_start",
                   "x_start", "y_start", "attacking_side", "team_in_possession_phase_type", "lead_to_shot", "frame_end"]].copy()
            o["label"], o["kind"], o["frame_a"], o["frame_b"], o["completed"] = "other", kind, fa.values, fb.values, comp.values
            others.append(o)
    A = pd.concat(allrows + others, ignore_index=True).rename(columns={"team_in_possession_phase_type": "phase"})
    teams = A.groupby("match").team_id.unique()
    names = A.drop_duplicates("team_id").set_index("team_id").team_shortname
    A["def_team_id"] = [next(t for t in teams[m] if t != tm) for m, tm in zip(A.match, A.team_id)]
    A["def_team"] = A.def_team_id.map(names)
    A["aid"] = np.arange(len(A))
    A["team_id"] = A.team_id.astype(int); A["def_team_id"] = A.def_team_id.astype(int)
    for c in ["player_id"]: A[c] = pd.to_numeric(A[c], errors="coerce")
    return A

