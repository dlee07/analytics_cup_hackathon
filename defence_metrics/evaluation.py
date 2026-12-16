"""Evaluating the latest model versions: pass-model checks against SkillCorner, integrity as a ball-recovery score,
and danger against what the possession produces next.

States are the end frames of player possessions (every possession not ending in a shot), as in the integrity notebook.
Each state gets:
  integrity  protection v3: Σ V·(1 − P_any) / Σ V over cells at or ahead of (ball x − 5 m), P_any = max(pass, carry) control;
  danger     the two most dangerous free attackers 3 s ahead (free_top2_3s);
  v_ball_loc the location-only value of the ball's spot (the baseline every check must beat).
Results are cached per match under cache/evaluation/.
"""
import os
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .config import CACHE, TEST_MATCHES, train_matches

OUT = CACHE / "evaluation"
EVAL_TRAIN = 8                     # integrity's recovery model is fitted on the first 8 training matches, as in the notebook


def _states(m_):
    path = OUT / f"states_{m_}.csv.gz"
    if path.exists():
        return m_, 0.0
    from . import model as M
    t0 = time.time()
    M.use_match(str(m_))
    pp = M.pp
    zone_w = M.V_flat
    rows = []
    for i in pp[pp.end_type != "shot"].index:
        e = pp.loc[i]
        try:
            st, ball = M.frame_state(int(e.frame_end), e.team_id, e.attacking_side)
            if ball is None:
                ball = np.array([e.x_end, e.y_end], float)
            if st.attacking.sum() < 7 or (~st.attacking).sum() < 7:
                continue
            pc = M.pitch_control(st, ball, carrier_id=e.player_id)
        except Exception:
            continue
        zone = M.CELLS[:, 0] >= ball[0] - 5
        deny = 1 - pc["p_any"].ravel()
        rows.append(dict(match=m_, event_id=e.event_id, pp_index=i, frame=int(e.frame_end),
                         phase=e.team_out_of_possession_phase_type, v_ball_loc=float(M.value_at(ball)),
                         integrity=float((zone_w[zone] * deny[zone]).sum() / zone_w[zone].sum()),
                         danger=M.danger_ext(st, ball, pc)["free_top2_3s"]))
    S = pd.DataFrame(rows)
    T = M.recovery_targets(pp).join(M.short_targets_n(pp, 2), how="outer").join(M.short_targets_n(pp, 4), how="outer")
    S = S.join(T, on="pp_index")
    S["regain_now"] = ((S.regain == 1) & (S.actions_before == 0)).astype(float)
    S["regain5"] = ((S.regain == 1) & (S.t_change <= 5)).astype(float)
    S.loc[S.regain.isna(), ["regain_now", "regain5"]] = np.nan
    S.to_csv(path, index=False)
    return m_, time.time() - t0


def _passes(m_):
    """Section 8's checks on every pass of a match: the model's P_succ at the real target, value if completed,
    and whether the attack picked the model's best real option."""
    path = OUT / f"passes_{m_}.csv.gz"
    if path.exists():
        return m_, 0.0
    from . import model as M
    t0 = time.time()
    M.use_match(str(m_))
    tgt = M.po_all[M.po_all.targeted == True].drop_duplicates("associated_player_possession_event_id") \
        .set_index("associated_player_possession_event_id")[["xpass_completion", "xthreat"]]
    rows = []
    for i in M.pp[M.pp.end_type == "pass"].index:
        try:
            o, st, ball, _, _ = M.evaluate_state(i, with_tiling=False)
        except Exception:
            continue
        if st.attacking.sum() < 7 or (~st.attacking).sum() < 7:
            continue
        rows.append({"match": m_, **{k: v for k, v in o.items() if k != "options"}})
    P = pd.DataFrame(rows).join(tgt, on="event_id")
    P.to_csv(path, index=False)
    return m_, time.time() - t0


def _run(fn, matches, processes):
    OUT.mkdir(parents=True, exist_ok=True)
    processes = processes or max(1, min(len(matches), os.cpu_count() or 1))
    t0 = time.time()
    if processes == 1:
        it = map(fn, matches)
    else:
        pool = get_context("fork").Pool(processes); it = pool.imap_unordered(fn, matches)
    for k, (m, secs) in enumerate(it, 1):
        if secs: print(f"  {fn.__name__.strip('_')} match {m} ({k}/{len(matches)}), {secs / 60:.1f} min; {(time.time() - t0) / 60:.1f} min so far", flush=True)
    if processes != 1:
        pool.close(); pool.join()


def collect(processes=None):
    """States for the 8 training and 5 held-out matches, and passes for the held-out matches."""
    tr = train_matches()[:EVAL_TRAIN]
    _run(_states, tr + TEST_MATCHES, processes)
    _run(_passes, TEST_MATCHES, processes)
    read = lambda pre, ms: pd.concat([pd.read_csv(OUT / f"{pre}_{m}.csv.gz") for m in ms], ignore_index=True)
    return read("states", tr), read("states", TEST_MATCHES), read("passes", TEST_MATCHES)


def pass_checks(P):
    """Held-out pass checks, all from the targeted option (so failed passes count)."""
    v = P[P.target_source == "targeted option"].dropna(subset=["real_p_succ"])
    v2 = v.dropna(subset=["xpass_completion"])
    vo = P[P.n_options >= 2]
    return pd.Series({
        "passes (5 held-out matches)": len(v),
        "pass completion AUC, target = receiver at release": roc_auc_score(v.pass_completed, v.p_succ_at_release_pos),
        "pass completion AUC, target = projected run": roc_auc_score(v.pass_completed, v.real_p_succ),
        "pass completion AUC, SkillCorner xpass_completion": roc_auc_score(v2.pass_completed, v2.xpass_completion),
        "ρ value if completed vs SkillCorner xthreat": spearmanr(v2.real_reward, v2.xthreat, nan_policy="omit").statistic,
        "passes with ≥ 2 real options": len(vo),
        "attack picked the model's best option": vo.picked_model_best.mean(),
        "… expected by picking at random": (1 / vo.n_options).mean(),
    })


def X_loc(d, cols):
    return np.column_stack([np.log(d.v_ball_loc), np.log(d.v_ball_loc) ** 2] + [d[c] for c in cols])


def regain_auc(tr, te, target, col="integrity", n=400, seed=4):
    """Held-out AUC of ball location alone vs location + integrity (both fitted on training), with a bootstrap 95% interval."""
    tr, te = tr.dropna(subset=[target]), te.dropna(subset=[target])
    base = LogisticRegression(max_iter=3000).fit(X_loc(tr, []), tr[target])
    full = LogisticRegression(max_iter=3000).fit(X_loc(tr, [col]), tr[target])
    pb, pf, y = base.predict_proba(X_loc(te, []))[:, 1], full.predict_proba(X_loc(te, [col]))[:, 1], te[target].to_numpy().astype(int)
    r = np.random.default_rng(seed); bs = []
    for _ in range(n):
        b = r.integers(0, len(y), len(y)); bs.append(roc_auc_score(y[b], pf[b]) - roc_auc_score(y[b], pb[b]))
    return dict(moments=len(te), rate=y.mean(), location=roc_auc_score(y, pb), location_plus_integrity=roc_auc_score(y, pf),
                gain_lo=np.percentile(bs, 2.5), gain_hi=np.percentile(bs, 97.5))


def rho_beyond(d, score, target):
    """Spearman ρ between score and target after removing a quadratic in log location value from both."""
    d = d.dropna(subset=[score, target]); lv = np.log(d.v_ball_loc.to_numpy())
    s, o = d[score].to_numpy(float), d[target].to_numpy(float)
    rs = s - np.polyval(np.polyfit(lv, s, 2), lv); ro = o - np.polyval(np.polyfit(lv, o, 2), lv)
    return spearmanr(rs, ro).statistic


def danger_rho(te, n=400, seed=6):
    """Danger vs the peak EPV over the next 2 / 4 actions, given the possession survives them, beyond location."""
    out = {}
    for k in (2, 4):
        d = te[te[f"survives{k}"] == 1]; r = np.random.default_rng(seed)
        bs = [rho_beyond(d.iloc[r.integers(0, len(d), len(d))], "danger", f"peak_next{k}") for _ in range(n)]
        out[f"peak EPV next {k} actions | possession survives"] = dict(moments=len(d), rho=rho_beyond(d, "danger", f"peak_next{k}"),
                                                                        lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5))
    return pd.DataFrame(out).T
