"""The play-type pipeline end to end, with every slow step cached under cache/.

classify (patterns + ordinary actions) -> outcomes (regain within 5 s, shot within 10 s) -> scoring (integrity, danger,
EPV at start and end; per-defender danger cuts) -> defensive shape -> one table X, adjusted for ball movement,
with the danger attribution chosen by `attribution` ("move": move window, carries 1 s; or "1s").
"""
import pandas as pd

from .config import CACHE
from .play_types import classify, outcomes, scoring, shape
from .play_types.analysis import add_shape, adjust, combine, set_attribution


def _cached(name, fn):
    path = CACHE / name
    if path.exists():
        return pd.read_csv(path, low_memory=False)
    df = fn()
    df.to_csv(path, index=False)
    return df


def play_types(attribution="move", processes=None):
    events = classify.load_events()
    A = _cached("actions.csv.gz", lambda: outcomes.outcomes(
        classify.classify().drop(columns=["players", "option_players"], errors="ignore"), events))
    S, R = scoring.run(A, processes=processes)
    SH = _cached("shape.csv.gz", lambda: shape.run(A[A.aid.isin(S.aid)]))
    X = adjust(combine(A, S))
    X = set_attribution(X, R, attribution)
    X = add_shape(X, SH)
    return dict(actions=A, X=X, attribution_rows=R, events=events)
