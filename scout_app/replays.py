"""Example tracking replays for the Opposition Scout (two actions per defending team and pattern).

Adapted from the app's move_windows.py: each replay runs from 1 s before the pattern's move window to at least
1 s after it, with integrity and danger every 0.2 s. Replays are tracking excerpts, so they are written locally to
scout_app/public/examples/ and never committed.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from defence_metrics.config import DATA
from defence_metrics.play_types.scoring import FPS, markers

REPLAYS = Path(__file__).resolve().parent / "public" / "examples"


def write(actions):
    from defence_metrics import model as M
    REPLAYS.mkdir(parents=True, exist_ok=True)
    A = actions[actions.label != "other"].sort_values(["match", "frame_a", "aid"])
    examples = A.groupby(["def_team", "label"]).head(2)
    for match, group in examples.groupby("match"):
        M.use_match(str(match))
        pitch = dict(length=M.match["pitch_length"], width=M.match["pitch_width"])
        events = M.events.drop_duplicates("event_id").set_index("event_id")
        phases = pd.read_csv(DATA / "matches" / str(match) / f"{match}_phases_of_play.csv")
        starts, holders = M.pp.frame_start.to_numpy(), M.pp.player_id.to_numpy()

        def measured(frame, r):
            try:
                st, ball = M.frame_state(frame, r.team_id, r.attacking_side)
                if ball is None or not len(st) or not st.attacking.any() or not (~st.attacking).any():
                    return None
                i = np.searchsorted(starts, frame, side="right") - 1
                mo = M.Moment(st, ball, holders[i] if i >= 0 else None)
                v = [M.FastDanger(mo)(), mo.I0]
                return [round(float(x), 6) for x in v] if np.isfinite(v).all() else None
            except Exception:
                return None

        def ball_at(frame, flip):
            _, ball = M.get_frame(frame)
            if ball is None or not np.isfinite(ball).all():
                return dict(ball=None)
            detected = json.loads(M.TRACK_LINES[frame])["ball_data"]["is_detected"] if M.TRACK_LINES is not None else None
            return dict(ball=[float(v * flip) for v in ball], ballDetected=detected)

        def players_at(frame_numbers, flip, team_id):
            """Hide off-pitch estimates and segments that imply implausible player speed."""
            hl, hw = pitch["length"] / 2, pitch["width"] / 2
            tracks = [{pid: (x, y) for pid, (x, y, _) in M.get_frame(f)[0].items()
                       if pid in M.pid_team and abs(x) <= hl and abs(y) <= hw} for f in frame_numbers]
            out = []
            for i, f in enumerate(frame_numbers):
                visible = []
                for pid, (x, y) in tracks[i].items():
                    for nb in (i - 1, i + 1):
                        if 0 <= nb < len(tracks) and pid in tracks[nb]:
                            if np.hypot(*np.subtract(tracks[nb][pid], (x, y))) <= 12 * abs(frame_numbers[nb] - f) / FPS:
                                visible.append([round(x * flip, 2), round(y * flip, 2), M.pid_team[pid] == team_id, pid])
                                break
                out.append(visible)
            return out

        for r in group.itertuples():
            period = phases[phases.period == r.period]
            lower, upper = int(period.frame_start.min()), int(period.frame_end.max())
            mk = markers(r, events)
            if mk is not None and not (lower <= mk[0] <= mk[1] <= upper and mk[0] < mk[1]):
                mk = None
            first, last = mk or (int(r.frame_a), int(r.frame_b) if pd.notna(r.frame_b) else int(r.frame_a) + 20)
            clip_start = max(lower, first - FPS)
            clip_end = min(upper, max(last + FPS, clip_start + 149))
            team_phases = period[period.team_in_possession_id == r.team_id]
            flip = -1 if r.attacking_side == "right_to_left" else 1
            frame_numbers = list(range(clip_start, clip_end + 1))
            frames = []
            for frame, visible in zip(frame_numbers, players_at(frame_numbers, flip, r.team_id)):
                shape = team_phases[(team_phases.frame_start <= frame) & (frame <= team_phases.frame_end)]
                shape_name = None if shape.empty else shape.iloc[-1].team_out_of_possession_phase_type
                frames.append(dict(t=round((frame - clip_start) / FPS, 2), players=visible,
                                   shape=shape_name if pd.notna(shape_name) else None, **ball_at(frame, flip)))
                if (frame - clip_start) % 2 == 0 or frame in (first, last):
                    frames[-1]["scores"] = measured(frame, r)
            a, b = measured(first, r), measured(last, r)
            minute, second = divmod(int((r.minute_start if pd.notna(r.minute_start) else 0) * 60), 60)
            clip = dict(frames=frames, pitch=pitch, sourceStart=clip_start, attack=r.team_shortname, defense=r.def_team,
                        clock=f"{minute:02d}:{second:02d}", exactWindow=mk is not None,
                        start=(first - clip_start) / FPS, end=(last - clip_start) / FPS,
                        change=[round(y - x, 6) for x, y in zip(a, b)] if mk and a and b else None)
            (REPLAYS / f"{r.aid}.json").write_text(json.dumps(clip, separators=(",", ":"), allow_nan=False), encoding="utf-8")
        print(f"  replays: match {match}, {len(group)} examples", flush=True)
