"""One picture of a moment: where integrity comes from, and which free attackers make up danger."""
import matplotlib.pyplot as plt
import numpy as np

from . import model as M


def danger_points(st, ball, pc, dt=3.0):
    """Each attacker's position dt seconds ahead (except the ball carrier), its value × (1 − coverage), and the top two."""
    att = st[st.attacking & ~st.gk].reset_index(drop=True)
    tg = att.drop(index=int(np.argmin(np.linalg.norm(att[["x", "y"]].to_numpy() - ball, axis=1)))).reset_index(drop=True)
    idx_def = np.where((~st.attacking) & (~st.gk))[0]
    p0, v0 = tg[["x", "y"]].to_numpy(), tg[["vx", "vy"]].to_numpy()
    pts = M._clip(p0 + dt * v0); tb = np.linalg.norm(pts - ball, axis=1) / M.V_BALL
    free = pc["v_ctx"].ravel()[M.grid_index(pts)] * (1 - M._cover(st, idx_def, pc["facing"], pts, tb))
    top = np.argsort(free)[::-1][:2]
    return p0, pts, free, top


def draw_state(st, ball, pc, title="", ax=None):
    """Background: each cell's share of integrity's weight that the defence protects (V · (1 − P_any)) in the zone
    integrity covers (from 5 m behind the ball to goal). Arrows: the two free attackers behind danger, 3 s ahead."""
    ax = ax or plt.subplots(figsize=(9, 6))[1]
    zone = (M.CELLS[:, 0] >= ball[0] - 5).reshape(len(M.GRID_Y), len(M.GRID_X))
    deny = 1 - pc["p_any"].reshape(zone.shape)
    show = np.where(zone, deny, np.nan)
    im = ax.imshow(show, origin="lower", extent=[-M.HALF_L, M.HALF_L, -M.HALF_W, M.HALF_W], cmap="Greens", vmin=0, vmax=1, alpha=0.8)
    plt.colorbar(im, ax=ax, fraction=0.03, label="defence controls the cell (1 − P_any)")
    ax.add_patch(plt.Rectangle((-M.HALF_L, -M.HALF_W), 2 * M.HALF_L, 2 * M.HALF_W, fill=False, color="grey"))
    ax.plot([0, 0], [-M.HALF_W, M.HALF_W], color="grey", lw=0.8)
    for sx in (-1, 1):
        ax.add_patch(plt.Rectangle((sx * M.HALF_L - (16.5 if sx > 0 else 0), -20.16), 16.5, 40.32, fill=False, color="grey", lw=0.8))
    a, d = st[st.attacking], st[~st.attacking]
    ax.scatter(d.x, d.y, s=60, c="#2c5aa0", edgecolor="white", zorder=3, label="defenders")
    ax.scatter(a.x, a.y, s=60, c="#c0392b", edgecolor="white", zorder=3, label="attackers")
    ax.scatter(*ball, s=30, c="black", zorder=4, label="ball")
    p0, pts, free, top = danger_points(st, ball, pc)
    for k in top:
        ax.annotate("", pts[k], p0[k], arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.5))
        ax.text(*pts[k], f" {free[k]:.3f}", color="#c0392b", fontsize=9, va="center")
    ax.set_xlim(-M.HALF_L - 1, M.HALF_L + 1); ax.set_ylim(-M.HALF_W - 1, M.HALF_W + 1); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([]); ax.legend(loc="lower left", fontsize=8, frameon=False, ncol=3)
    ax.set_title(title, fontsize=11)
    return ax
