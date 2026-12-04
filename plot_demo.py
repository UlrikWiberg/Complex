"""First test: one simulation -> (1) spatial snapshot, (2) state curves, (3) stacked plot.
Usage:  python plot_demo.py none
        python plot_demo.py baseline
        python plot_demo.py adaptive [T_local R_speed]     (default 0 0.0)
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from epidemic_ea import *

COL = {S: "#7fc97f", A: "#f0c030", SY: "#f08c30", C: "#e8453c", D: "#000000", R: "#6a7fdb"}


def make_figure(r, params, title, path, snap_t):
    N, T = params.N, params.T
    t = np.arange(T)
    f = {s: r["counts"][:, s] / N for s in range(6)}
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))

    pos, state, restr = r["snapshot"]
    for s in (S, A, SY, C, D, R):
        m = (state == s) & ~restr
        ax[0].scatter(pos[m, 0], pos[m, 1], s=18, c=COL[s], label=NAMES[s])
    if restr.any():   # quarantined agents: black ring around their state colour
        ax[0].scatter(pos[restr, 0], pos[restr, 1], s=34, facecolors=[COL[s] for s in state[restr]],
                      edgecolors="black", linewidths=1.3, label="Quarantined (ring)")
    ax[0].set_xlim(0, params.L); ax[0].set_ylim(0, params.L); ax[0].set_aspect("equal")
    ax[0].set_title(f"t = {snap_t}  ({title})")
    ax[0].legend(loc="upper left", bbox_to_anchor=(0, -0.08), ncol=3, fontsize=7, frameon=False)

    for s in (S, A, SY, C, D, R):
        ax[1].plot(t, f[s], c=COL[s], label=NAMES[s])
    ax[1].plot(t, 1 - f[S], c="tab:blue", ls="--", label="Total infected")
    ax[1].plot(t, r["quarantined"] / N, c="gray", ls=":", lw=2, label="Quarantined")
    ax[1].set_xlabel("Step"); ax[1].set_ylim(0, 1.02); ax[1].grid(alpha=.3)
    ax[1].legend(fontsize=7, loc="center right"); ax[1].set_title("Fractions over time")

    order = [A, SY, C, D, R, S]
    ax[2].stackplot(t, *[f[s] for s in order], colors=[COL[s] for s in order],
                    labels=[NAMES[s] for s in order])
    ax[2].set_xlabel("Step"); ax[2].set_ylim(0, 1); ax[2].set_title("Stacked")
    ax[2].legend(loc="upper right", fontsize=7)
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "none"
    params = Params()
    if which == "adaptive":
        T_l = int(sys.argv[2]) if len(sys.argv) > 2 else 0
        r_s = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
        policy = ("adaptive", T_l, r_s)
    else:
        policy = {"none": ("none",), "baseline": baseline_policy(params)}[which]
    snap_t = 60
    r = simulate(params, policy, seed=1, record=True, snapshot_t=snap_t)
    out = f"demo_{which}.png"
    make_figure(r, params, which, out, snap_t)
    print(f"peak={r['peak']:.3f} total={r['total']:.3f} deaths={r['deaths']:.3f} cost={r['cost']} -> {out}")