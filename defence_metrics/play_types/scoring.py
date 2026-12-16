"""Score every pattern action (and a sample of ordinary actions) with integrity and danger, and attribute danger to defenders.

For each action, at its start (a) and end (b) frames:
  I    integrity v3 (protection of the area from the ball to goal),
  D    danger (the two most dangerous free attackers, 3 s ahead),
  EPV  contextual ball value (used only by the scout app's EPV column),
  bx, by  ball location.
For each pattern action, per outfield defender at the end frame, two danger cuts (how much lower danger would be had this
defender alone moved to the best spot he could reach):
  cut_move  the scouting app's move-window method: reach measured from the pattern's first frame to its last;
  cut_1s    the original method: reach measured from 1 s before the end frame.
Defender-beating carries have no reviewed take-on frame, so they only get cut_1s (and use it in the analysis).

Results are cached per match under cache/play_types/, so an interrupted run resumes where it stopped.
"""
import os
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd

from ..config import CACHE, DATA

OUT = CACHE / "play_types"
FPS = 10
BASELINE_PER_KIND = 4000          # ordinary passes, carries and runs scored as the comparison group, per kind


def scored_set(A):
    """Every pattern action plus a fixed random sample of ordinary ('other') actions of each kind."""
    rel = A[A.label != "other"]
    oth = A[A.label == "other"]
    base = pd.concat([oth[oth.kind == k].sample(min((oth.kind == k).sum(), BASELINE_PER_KIND), random_state=3)
                      for k in ["pass", "carry", "run"]])
    return pd.concat([rel, base])


def markers(action, events):
    """Move window: the pattern's first and last frame (cutbacks start at the linked run; carries have none)."""
    first, last = int(action.frame_a), int(action.frame_b)
    if action.label == "cutback":
        if action.event_id not in events.index:
            return None
        option = events.loc[action.event_id]
        run_id = option.associated_off_ball_run_event_id
        if pd.isna(run_id) or run_id not in events.index:
            return None
        run = events.loc[run_id]
        if (run.event_type != "off_ball_run" or run.player_id != option.player_id
                or run.period != option.period or not run.frame_start <= first):
            return None
        first = int(run.frame_start)
    if action.label == "defender_beating_carry":
        return None
    return first, last


def best_cut(M, danger, actual, defender, origin, xy, elapsed):
    """Coarse grid over the reachable disc (about nine steps across), refined near the three best spots."""
    cand = M.reachable_spots(origin, xy, elapsed, n_across=9)
    ranked = sorted((v, i) for i, pos in enumerate(cand) if np.isfinite(v := danger(defender, pos)))
    if not ranked:
        return np.nan
    best = cand[[i for _, i in ranked[:3]]]
    fine = M.reachable_spots(origin, xy, elapsed, n_across=9, around=best)[1:]
    low = min([actual, ranked[0][0], *(danger(defender, p) for p in fine)])
    return actual - low


def score_match(args):
    """Score one match; writes cache/play_types/scores_<match>.csv.gz and attr_<match>.csv.gz."""
    m_, A = args
    out_s, out_a = OUT / f"scores_{m_}.csv.gz", OUT / f"attr_{m_}.csv.gz"
    if out_s.exists() and out_a.exists():
        return m_, 0.0
    from .. import model as M
    t0 = time.time()
    M.use_match(str(m_))
    events = M.events.drop_duplicates("event_id").set_index("event_id")
    ph = pd.read_csv(DATA / "matches" / str(m_) / f"{m_}_phases_of_play.csv")
    starts, holders = M.pp.frame_start.to_numpy(), M.pp.player_id.to_numpy()
    def state(F, r, moment=True):
        """(state, ball, Moment) at frame F for the action's attacking team. Moments hold large arrays, so none are kept."""
        try:
            players, _ = M.get_frame(int(F))
            if not any(pid in M.pid_team for pid in players):
                return None, None, None
            st, ball = M.frame_state(int(F), r.team_id, r.attacking_side)
            mo = None
            if moment and ball is not None and st is not None and len(st) and st.attacking.any() and (~st.attacking).any():
                i = np.searchsorted(starts, F, side="right") - 1
                mo = M.Moment(st, ball, holders[i] if i >= 0 else None)
            return st, ball, mo
        except Exception:
            return None, None, None

    vals = {}
    def measure(F, r):
        """Integrity, danger, EPV and ball location at frame F (cached: small)."""
        key = (int(F), r.team_id)
        if key not in vals:
            st, ball, mo = state(F, r)
            v = None
            if mo is not None:
                try:
                    epv = M.ball_value(st, ball, M.facing_from_motion(st, ball))
                except Exception:
                    epv = np.nan
                v = dict(I=mo.I0, D=float(M.FastDanger(mo)()), EPV=epv, bx=ball[0], by=ball[1])
            vals[key] = v
        return vals[key]

    S, R = [], []
    for r in A.itertuples():
        rec = dict(aid=r.aid, match=m_)
        for tag, F in [("a", r.frame_a), ("b", r.frame_b)]:
            if pd.notna(F) and (v := measure(F, r)) is not None:
                rec.update({f"{k}_{tag}": x for k, x in v.items()})
        S.append(rec)
        if r.label == "other" or pd.isna(r.frame_b):
            continue
        per = ph[ph.period == r.period]; lo, hi = int(per.frame_start.min()), int(per.frame_end.max())
        mk = markers(r, events)
        end = int(r.frame_b)
        if mk is not None and not (lo <= mk[0] <= mk[1] <= hi and mk[0] < mk[1]):
            mk = None
        st_end, ball_end, mo = state(end, r)
        if mo is None:
            continue
        st_1s = state(end - FPS, r, moment=False)[0]
        st_mv = state(mk[0], r, moment=False)[0] if mk else None
        ball_2s = state(end + 2 * FPS, r, moment=False)[1]
        danger = M.FastDanger(mo); actual = danger()
        if not np.isfinite(actual):
            continue
        b2 = ball_2s if ball_2s is not None else (np.nan, np.nan)
        for d in mo.movable:
            pid = mo.st.player_id.iloc[d]; xy = mo.st.loc[d, ["x", "y"]].to_numpy(float)
            rec = dict(aid=r.aid, match=m_, label=r.label, player_id=int(pid), x=xy[0], y=xy[1], D=actual,
                       ball_x=ball_end[0], ball_y=ball_end[1], b2x=b2[0], b2y=b2[1],
                       move_start=mk[0] if mk else np.nan, move_end=mk[1] if mk else np.nan)
            o1 = st_1s[st_1s.player_id == pid] if st_1s is not None and len(st_1s) else []
            rec["cut_1s"] = best_cut(M, danger, actual, d, o1, xy, 1.0) if len(o1) else np.nan
            if mk:
                om = st_mv[st_mv.player_id == pid] if st_mv is not None and len(st_mv) else []
                rec["cut_move"] = best_cut(M, danger, actual, d, om, xy, (mk[1] - mk[0]) / FPS) if len(om) else np.nan
            R.append(rec)
    pd.DataFrame(S).to_csv(out_s, index=False)
    pd.DataFrame(R).to_csv(out_a, index=False)
    return m_, time.time() - t0


def run(A, processes=None, matches=None):
    """Score the scored set of `A` (from classify + outcomes), one match per worker; returns (scores, attribution)."""
    OUT.mkdir(parents=True, exist_ok=True)
    A = scored_set(A)
    todo = sorted(A.match.unique()) if matches is None else matches
    jobs = [(m, A[A.match == m]) for m in todo]
    processes = processes or max(1, min(len(jobs), os.cpu_count() or 1))
    t0 = time.time()
    if processes == 1:
        done = map(score_match, jobs)
    else:
        pool = get_context("fork").Pool(processes)
        done = pool.imap_unordered(score_match, jobs)
    for k, (m, secs) in enumerate(done, 1):
        if secs: print(f"  scored match {m} ({k}/{len(jobs)}), {secs / 60:.1f} min; {(time.time() - t0) / 60:.1f} min so far", flush=True)
    if processes != 1:
        pool.close(); pool.join()
    return load(todo)


def load(matches=None):
    pick = lambda pre: sorted(OUT.glob(f"{pre}_*.csv.gz")) if matches is None else [OUT / f"{pre}_{m}.csv.gz" for m in matches]
    S = pd.concat([pd.read_csv(f) for f in pick("scores")], ignore_index=True)
    R = pd.concat([pd.read_csv(f) for f in pick("attr") if os.path.getsize(f) > 30], ignore_index=True)
    return S, R
